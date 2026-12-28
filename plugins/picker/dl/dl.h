/***************************************************************************
 *   Copyright (C) by ETHZ/SED                                             *
 *                                                                         *
 * This program is free software: you can redistribute it and/or modify    *
 * it under the terms of the GNU Affero General Public License as published*
 * by the Free Software Foundation, either version 3 of the License, or    *
 * (at your option) any later version.                                     *
 *                                                                         *
 * This program is distributed in the hope that it will be useful,         *
 * but WITHOUT ANY WARRANTY; without even the implied warranty of          *
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the           *
 * GNU Affero General Public License for more details.                     *
 *                                                                         *
 *                                                                         *
 *   Developed by Luca Scarabello <luca.scarabello@sed.ethz.ch>            *
 ***************************************************************************/


#ifndef SCDLRTPICKER_DL_H
#define SCDLRTPICKER_DL_H


#include <seiscomp/processing/picker.h>
#include "onnxmodel.h"
#include "resampler.h"

#include <memory>
#include <vector>


namespace Seiscomp {
namespace Processing {


/**
 * @brief Deep-learning P picker running an arbitrary ONNX model (see
 *        OnnxSession) once scautopick's STA/LTA Detector has triggered.
 *        Registered as "DL1C" (vertical only) and "DL3C" (Z+N+E);
 *        NComponents must match the model's
 *        seiscomp.picker.numComponents, or setup() fails.
 *
 * Window placement replaces the classical noiseBegin/signalBegin/
 * signalEnd (setup() warns and ignores those if set):
 *   - minLatency/maxLatency: seconds after the trigger where the
 *     earliest/latest evaluation window ends. maxLatency defaults to
 *     half the model window (centred on the trigger, best quality).
 *   - maxAttempts: number of windows spread over [minLatency,
 *     maxLatency]; auto-computed if unset.
 *   - strategy: "fast" accepts the first window clearing
 *     minConfidence; "best" evaluates every window and keeps the most
 *     confident.
 *
 * feed() resamples each component to the model's sampleRate first
 * (skipped if seiscomp.picker.resample = false).
 *
 * If the model also exports "S", a P peak is rejected when the S curve
 * at that same sample is >= 80% of it -- guards against a window that
 * also contains the real S arrival (see process()).
 *
 * If the model also declares seiscomp.picker.polarityLabels, the
 * first-motion polarity at the picked sample is read and set on the
 * Result as up/down whenever it reaches polarityMinConfidence
 * (default 0.5); below that it is set to UNDECIDABLE if
 * polarityUndecidable is on (default off), left unset otherwise (see
 * onnxmodel.h::ReadPolarity()). Every pick whose polarity was assessed
 * carries the up/down values read as comments (see finalizePick()).
 * If it
 * declares seiscomp.picker.uncertaintyLabels, the picked sample's
 * time uncertainty is read the same way (see ReadUncertainty());
 * without either, both are left unset/-1, same as before these were
 * supported. Neither requires any config beyond the model itself,
 * except polarityMinConfidence/polarityUndecidable.
 *
 * The model's polarity refers to the counts of the vertical channel;
 * setup() relates it to the ground motion from the channel's inventory
 * dip and gain sign (see onnxmodel.h::VerticalPolaritySense()): up and
 * down are swapped for a sensor pointing down or with a negative gain,
 * and polarity is left unset for one more than polarityMaxTilt
 * (default 20) degrees off vertical. Picks are not affected.
 *
 * Configuring uncertaintyMap (unset by default) derives the uncertainty
 * from the pick's own confidence instead: "confidence:seconds" points
 * the confidence is linearly interpolated between, steps allowed (see
 * onnxmodel.h::ParseUncertaintyMap() and ConfidenceToUncertainty()).
 * When set, it takes precedence over the model's uncertaintyLabels,
 * e.g. to calibrate a model's uncertainties or to replace them.
 */
template <int NComponents>
class DLPicker : public Picker {
	public:
		enum class Strategy { Fast, Best };

		// An attempt's polarity, as set on the Result, and whether and
		// with which up/down values the model's polarity was read.
		struct PolarityInfo {
			OPT(Polarity) polarity;
			bool          assessed = false;
			double        up = 0.0;
			double        down = 0.0;
		};

		DLPicker();

	public:
		bool setup(const Settings &settings) override;

		void computeTimeWindow() override;

		const std::string &methodID() const override;
		const std::string &filterID() const override;

		void finalizePick(DataModel::Pick *pick) const override;

		// Resamples to the model's sampleRate before Picker::feed();
		// see resampler.h.
		bool feed(const Record *rec) override;

	protected:
		// Overridden instead of the base Picker::process(): that gates
		// acceptance on snrMin (wrong semantics for a [0,1] confidence)
		// and drives calculatePick() over continuousData(); this
		// evaluates the ONNX model directly against its own window
		// instead.
		void process(const Record *record, const DoubleArray &filteredData) override;

		// Pure virtual in Picker; unused here -- process() evaluates
		// the model directly.
		bool calculatePick(int n, const double *data,
		                   int signalStartIdx, int signalEndIdx,
		                   int &triggerIdx, int &lowerUncertainty,
		                   int &upperUncertainty, double &snr,
		                   OPT(Polarity) &polarity) override;

	private:
		// Emits a Result for an already-evaluated attempt; shared by
		// both strategy paths in process(). polarity/lowerUncertainty/
		// upperUncertainty come from ReadPolarity()/ReadUncertainty()
		// at the winning attempt's pick; polarity unset or
		// uncertainty -1 if the model doesn't declare them.
		void acceptPick(const Record *record, const Core::Time &pickTime,
		                 double confidence, const PolarityInfo &polarity,
		                 double lowerUncertainty, double upperUncertainty);

	private:
		// Wraps the process-wide cached OnnxSession; fresh per trigger.
		OnnxPickerStreamPtr _onnxStream;
		double              _minConfidence;
		double              _lastConfidence;
		Strategy            _strategy;

		// Minimum ReadPolarity() confidence to set Result::polarity;
		// see the class comment.
		double              _polarityMinConfidence;

		// Below _polarityMinConfidence: UNDECIDABLE if true, unset
		// otherwise; see the class comment.
		bool                _polarityUndecidable;

		// The vertical channel's orientation as it affects polarity;
		// set in setup(), see the class comment.
		PolaritySense       _polaritySense;

		// The just-accepted pick's polarity, for finalizePick()
		PolarityInfo        _lastPolarity;

		// Confidence-derived uncertainty, overriding the model's
		// uncertaintyLabels; empty unless configured. See the class
		// comment and ConfidenceToUncertainty().
		UncertaintyMap      _uncertaintyMap;

		std::unique_ptr<ComponentResampler<NComponents>> _rateAdapter;

		// Window-end delays (s after trigger); computed once in setup().
		std::vector<double> _attemptDelays;
		std::size_t         _nextAttempt;

		// Best S-free P peak seen so far (and its polarity/uncertainty,
		// read at the same sample), what strategy=best accepts once
		// every attempt has run.
		double              _bestConfidence;
		Core::Time          _bestPickTime;
		PolarityInfo        _bestPolarity;
		double              _bestLowerUncertainty;
		double              _bestUpperUncertainty;

		// Highest raw P value seen across all attempts, for a
		// meaningful confidence on the reject (LowSNR) path.
		double              _bestRawConfidence;
};


}
}


#endif
