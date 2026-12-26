package runtime

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/project-horizon/horizon-core/services/ai/knowledge"
)

// SensorObservation is the modality-neutral contract at the physical sensor
// boundary. Numeric values are normalized to [-1, 1] by the sensor adapter;
// labels and provenance remain metadata and never become neural identity.
type SensorObservation struct {
	// Attribution metadata, deliberately excluded from NeuralVector and Fields.
	LearnVerifiedConsequence bool                        `json:"learn_verified_consequence,omitempty"`
	TrackContribution        string                      `json:"track_contribution,omitempty"`
	ObservedFeedbackTo       string                      `json:"observed_feedback_to,omitempty"`
	ConsumedPopulation       []knowledge.NodeID          `json:"consumed_population,omitempty"`
	CompositionScene         *knowledge.CompositionScene `json:"composition_scene,omitempty"`
	// NoiseTolerance is a declared maximum per-measurement-coordinate
	// deviation for receptive-field recovery. Zero requires exact input.
	NoiseTolerance     float64          `json:"noise_tolerance,omitempty"`
	SessionID          string           `json:"session_id,omitempty"`
	Fields             []SensorField    `json:"fields,omitempty"`
	Modality           string           `json:"modality"`
	Source             string           `json:"source"`
	Timestamp          time.Time        `json:"timestamp"`
	SampleID           string           `json:"sample_id"`
	ChannelStates      []float64        `json:"channel_states"`
	SpatialCoordinates []float64        `json:"spatial_coordinates,omitempty"`
	TemporalDelta      []float64        `json:"temporal_delta,omitempty"`
	Confidence         float64          `json:"confidence"`
	Provenance         SensorProvenance `json:"provenance"`
}

// SensorProvenance identifies how a measurement was obtained without
// assigning semantic meaning to its neural representation.
type SensorProvenance struct {
	Adapter         string   `json:"adapter,omitempty"`
	CalibrationID   string   `json:"calibration_id,omitempty"`
	ParentSampleIDs []string `json:"parent_sample_ids,omitempty"`
}

var ErrInvalidSensorObservation = errors.New("invalid sensor observation")

// Clone returns an ownership-safe copy of the observation and all nested slices.
func (s SensorObservation) Clone() SensorObservation {
	out := s
	if s.CompositionScene != nil {
		scene, _ := freezeComposition(*s.CompositionScene)
		out.CompositionScene = &scene
	}
	out.ChannelStates = append([]float64(nil), s.ChannelStates...)
	out.SpatialCoordinates = append([]float64(nil), s.SpatialCoordinates...)
	out.TemporalDelta = append([]float64(nil), s.TemporalDelta...)
	out.Provenance.ParentSampleIDs = append([]string(nil), s.Provenance.ParentSampleIDs...)
	if len(s.Fields) > 0 {
		out.Fields = append([]SensorField(nil), s.Fields...)
		for i := range out.Fields {
			out.Fields[i].Values = append([]float64(nil), s.Fields[i].Values...)
			out.Fields[i].Coordinates = append([]float64(nil), s.Fields[i].Coordinates...)
		}
	}
	return out
}

// Validate rejects ambiguous or non-finite physical input before it reaches
// the canonical brain. Numeric feature arrays are expected to be normalized.
func (s SensorObservation) Validate() error {
	if s.LearnVerifiedConsequence && (s.SessionID == "" || (s.TrackContribution == "forecast") == (s.ObservedFeedbackTo != "") ||
		(s.ObservedFeedbackTo != "" && len(s.ConsumedPopulation) == 0)) {
		return errors.New("verified learning requires an identified episode and a forecast or acknowledged measurement")
	}
	if s.CompositionScene != nil {
		if err := s.CompositionScene.Validate(); err != nil {
			return err
		}
		if s.Modality != "simulator" || !s.CompositionScene.ObservedAt.Equal(s.Timestamp) {
			return errors.New("composition scene requires the contemporaneous numeric simulator boundary")
		}
	}
	if math.IsNaN(s.NoiseTolerance) || math.IsInf(s.NoiseTolerance, 0) || s.NoiseTolerance < 0 || s.NoiseTolerance > 1 {
		return fmt.Errorf("%w: noise tolerance must be finite and within [0,1]", ErrInvalidSensorObservation)
	}
	if s.NoiseTolerance > 0 && len(s.Fields) > 0 {
		return fmt.Errorf("%w: measurement tolerance is only defined for unscoped numeric observations", ErrInvalidSensorObservation)
	}
	if s.SessionID != "" && strings.TrimSpace(s.SessionID) == "" {
		return fmt.Errorf("%w: blank session", ErrInvalidSensorObservation)
	}
	if strings.TrimSpace(s.Modality) == "" || strings.TrimSpace(s.Source) == "" || strings.TrimSpace(s.SampleID) == "" || s.Timestamp.IsZero() {
		return fmt.Errorf("%w: modality, source, sample_id and timestamp are required", ErrInvalidSensorObservation)
	}
	if len(s.Fields)+len(s.ChannelStates)+len(s.SpatialCoordinates)+len(s.TemporalDelta) == 0 {
		return fmt.Errorf("%w: no numeric sensor state", ErrInvalidSensorObservation)
	}
	if len(s.ChannelStates) > 64 || len(s.SpatialCoordinates) > 64 || len(s.TemporalDelta) > 64 {
		return fmt.Errorf("%w: each numeric feature group is limited to 64 values", ErrInvalidSensorObservation)
	}
	if math.IsNaN(s.Confidence) || math.IsInf(s.Confidence, 0) || s.Confidence < 0 || s.Confidence > 1 {
		return fmt.Errorf("%w: confidence must be finite and within [0,1]", ErrInvalidSensorObservation)
	}
	for name, values := range map[string][]float64{
		"channel_states":      s.ChannelStates,
		"spatial_coordinates": s.SpatialCoordinates,
		"temporal_delta":      s.TemporalDelta,
	} {
		for i, value := range values {
			if math.IsNaN(value) || math.IsInf(value, 0) || value < -1 || value > 1 {
				return fmt.Errorf("%w: %s[%d] must be finite and within [-1,1]", ErrInvalidSensorObservation, name, i)
			}
		}
	}
	return s.validateFields()
}

// NeuralVector produces a deterministic numeric pattern without converting
// sensor input to a token, hash, or semantic label. Section markers preserve
// the distinction between channel, spatial, and temporal coordinates.
func (s SensorObservation) NeuralVector() (knowledge.NeuralVector, error) {
	if err := s.Validate(); err != nil {
		return knowledge.NeuralVector{}, err
	}
	if len(s.Fields) > 0 {
		return knowledge.NeuralVector{}, fmt.Errorf("%w: local fields require factorized projection", ErrInvalidSensorObservation)
	}
	values := []float64{1, float64(len(s.ChannelStates)) / 64}
	values = append(values, s.ChannelStates...)
	values = append(values, -1, float64(len(s.SpatialCoordinates))/64)
	values = append(values, s.SpatialCoordinates...)
	values = append(values, 0.5, float64(len(s.TemporalDelta))/64)
	values = append(values, s.TemporalDelta...)
	values = append(values, s.Confidence)
	return knowledge.NewNeuralVector(values), nil
}

// ProcessSensorObservation projects structured sensor state directly into the
// canonical neural substrate. It deliberately bypasses lexical grounding:
// numeric sensor channels must not be collapsed into a synthetic token.
const (
	scopedSensorFeedbackVersion = 1
	orderedSensorBindingVersion = 2
	boundVersion                = 3
	continuityVersion           = 4
	measuredCorrectionVersion   = 5
)

func (o *CognitiveOrchestrator) ProcessSensorObservation(sensor SensorObservation) (CognitiveInterpretation, error) {
	version := scopedSensorFeedbackVersion
	if len(sensor.Fields) > 0 {
		version = measuredCorrectionVersion
	}
	return o.processSensorObservation(sensor, version)
}

func (o *CognitiveOrchestrator) processSensorObservation(sensor SensorObservation, feedbackVersion int) (CognitiveInterpretation, error) {
	if o == nil || o.Runtime == nil || o.Runtime.brain == nil {
		return CognitiveInterpretation{}, errors.New("cognitive orchestrator is not initialized")
	}
	delivery := sensor.Fields
	sensor = sensor.Clone()
	if err := sensor.Validate(); err != nil {
		return CognitiveInterpretation{}, err
	}

	var vector knowledge.NeuralVector
	var err error
	if len(sensor.Fields) == 0 {
		vector, err = sensor.NeuralVector()
		if err != nil {
			return CognitiveInterpretation{}, err
		}
	}

	type processedSensor struct {
		output     CognitiveOutput
		ids        []knowledge.NodeID
		similarity float64
		bindings   []knowledge.SensoryFieldBinding
	}
	// The runtime lock protects the entire canonical sensor mutation:
	// timestamp/duplicate validation, projection, cognition and temporal
	// reinforcement. Independent Process/Think/Learn calls cannot interleave.
	// Durable crash recovery remains a separate concern: an event-log failure
	// after projection can still require recovery from a known checkpoint.
	result, err := func() (processedSensor, error) {
		r := o.Runtime
		r.mu.Lock()
		defer r.mu.Unlock()
		if err := r.admitCommandLocked(EventTypeSensorIntent); err != nil {
			return processedSensor{}, err
		}
		if sensor.CompositionScene != nil && r.composition == nil {
			return processedSensor{}, errors.New("neural composition is disabled")
		}
		if sensor.CompositionScene != nil && r.composition.Scene != nil && sensor.Timestamp.Before(r.composition.Scene.ObservedAt) {
			return processedSensor{}, errors.New("composition scene timestamp regressed")
		}
		if sensor.NoiseTolerance > 0 && !r.dynamicsEncoding.HasStableProjection() {
			return processedSensor{}, fmt.Errorf("%w: noise tolerance requires stable projection dynamics", ErrInvalidSensorObservation)
		}

		if !r.lastObservationAt.IsZero() && sensor.Timestamp.Before(r.lastObservationAt) {
			return processedSensor{}, fmt.Errorf("%w: timestamp %s precedes last observation %s", ErrInvalidSensorObservation, sensor.Timestamp.UTC().Format(time.RFC3339Nano), r.lastObservationAt.UTC().Format(time.RFC3339Nano))
		}
		if _, exists := r.processedEvents[sensor.SampleID]; exists {
			return processedSensor{}, fmt.Errorf("duplicate sensor sample ID %q", sensor.SampleID)
		}

		if sensor.TrackContribution != "" || sensor.ObservedFeedbackTo != "" {
			if !r.dynamicsEncoding.HasEvidenceProvenance() {
				return processedSensor{}, errors.New("credit requires current neural dynamics")
			}
			if err := r.activation.CheckContribution(sensor.SampleID, sensor.TrackContribution, sensor.ObservedFeedbackTo, sensor.Timestamp); err != nil {
				return processedSensor{}, err
			}
			if sensor.LearnVerifiedConsequence && sensor.ObservedFeedbackTo != "" && !r.activation.ConfirmedEpisode(sensor.ObservedFeedbackTo, sensor.SessionID) {
				return processedSensor{}, errors.New("verified consequence must match its forecast episode")
			}
			if sensor.ObservedFeedbackTo != "" && !r.activation.ConfirmedConsumption(sensor.ObservedFeedbackTo, sensor.ConsumedPopulation) {
				return processedSensor{}, errors.New("no matching output receipt")
			}
		}
		// Write the replayable sensor intent before mutating the neural substrate.
		// A failed/uncertain journal append poisons this runtime until recovery.
		if !r.dynamicsEncoding.HasObservedFeedback() {
			feedbackVersion = 0
		}
		if feedbackVersion >= boundVersion {
			sortFields(sensor.Fields)
		}
		journaled := r.eventLog != nil
		var intentHash string
		if journaled {
			intentEvent := Event{
				ID: sensor.SampleID, Source: sensor.Source, Modality: sensor.Modality, EpisodeID: sensor.SessionID,
				Timestamp: sensor.Timestamp.UTC(), Cycles: 1, SensorObservation: &sensor,
			}
			intent := LoggedEvent{
				SensorFeedbackVersion: feedbackVersion,
				SchemaVersion:         EventLogSchemaVersion, BrainIdentity: BrainIdentity, DynamicsEncoding: r.dynamicsEncoding, SurfaceEncoding: r.surfaceEncoding,
				Sequence: r.seq + 1, Type: EventTypeSensorIntent,
				Timestamp: sensor.Timestamp.UTC(), Event: cloneEvent(intentEvent),
			}
			r.decorateCompositionJournalLocked(&intent)
			if err := validateJournalPayload(intent); err != nil {
				return processedSensor{}, err
			}
			intentHash, err = sensorIntentHash(intent)
			if err != nil {
				return processedSensor{}, err
			}
			if err := r.eventLog.Append(intent); err != nil {
				r.markRecoveryRequiredLocked()
				return processedSensor{}, fmt.Errorf("%w: append sensor intent: %v", ErrRuntimeRecoveryRequired, err)
			}
		}

		complete := false
		defer func() {
			if !complete {
				r.markRecoveryRequiredLocked()
			}
		}()
		r.transactionFaultLocked("sensor-after-intent")
		r.settleMemoryTimeLocked(sensor.Timestamp)
		if sensor.CompositionScene != nil {
			scene, _ := freezeComposition(*sensor.CompositionScene)
			r.composition.Scene = &scene
		}
		var population knowledge.ProjectionPopulation
		var bindings []knowledge.SensoryFieldBinding
		responses := map[knowledge.NodeID]float64{}
		var ids []knowledge.NodeID
		if len(sensor.Fields) > 0 {
			bindings, ids, err = r.projectSensorFieldsLocked(sensor, responses)
		} else {
			population, err = r.brain.ProjectVectorPopulationWithDynamicsAt(vector, GroundingThreshold, 4, sensor.Timestamp, r.dynamicsEncoding, sensor.projectionTolerance())
			for _, unit := range population.Units {
				ids = append(ids, unit.NodeID)
			}
		}
		if err != nil {
			r.markRecoveryRequiredLocked()
			return processedSensor{}, fmt.Errorf("%w: sensor projection: %v", ErrRuntimeRecoveryRequired, err)
		}
		if len(ids) == 0 {
			r.markRecoveryRequiredLocked()
			return processedSensor{}, fmt.Errorf("%w: sensor projection produced no neural population", ErrRuntimeRecoveryRequired)
		}
		event := Event{
			ID: sensor.SampleID, Source: sensor.Source, Modality: sensor.Modality, EpisodeID: sensor.SessionID,
			Timestamp: sensor.Timestamp.UTC(), Cycles: 1,
			StimulusNodeIDs: ids, SensorObservation: &sensor,
		}
		if sensor.TrackContribution != "" || sensor.ObservedFeedbackTo != "" {
			event.TrackContribution = sensor.TrackContribution
			event.ObservedFeedbackTo = sensor.ObservedFeedbackTo
			event.ConsumedPopulation = sensor.ConsumedPopulation
			event.CreditVersion = 1
			event.LearnVerifiedConsequence = sensor.LearnVerifiedConsequence
			event.NeuralTrace = &knowledge.ObservationTrace{Stimulus: [][]knowledge.NodeID{ids}}
		}
		if feedbackVersion == orderedSensorBindingVersion && r.dynamicsEncoding.HasOrderedObservations() {
			if data := orderedSensorBindings(bindings); len(data) > 0 {
				if event.NeuralTrace == nil {
					event.NeuralTrace = &knowledge.ObservationTrace{Stimulus: [][]knowledge.NodeID{ids}}
				}
				event.NeuralTrace.Data = data
			}
		}
		if feedbackVersion >= boundVersion && r.dynamicsEncoding.HasOrderedObservations() {
			data, err := r.boundData(sensor, bindings)
			if err != nil {
				r.markRecoveryRequiredLocked()
				return processedSensor{}, fmt.Errorf("%w: role: %v", ErrRuntimeRecoveryRequired, err)
			}
			if feedbackVersion >= continuityVersion && sensor.SessionID != "" && sensor.Confidence > 0 && sensor.Provenance.Adapter != "" {
				event.measuredCorrection = feedbackVersion == measuredCorrectionVersion
				event.stream = knowledge.NativeDigest([]string{sensor.Source, sensor.Modality, sensor.Provenance.Adapter, sensor.Provenance.CalibrationID})
				event.sample = sensor.SampleID
				for _, f := range sensor.Fields {
					if f.TemporalOffsetNS != 0 {
						event.stream = ""
						event.sample = ""
						break
					}
				}
			}
			event.responses = responses
			event.fields = bindings
			if event.NeuralTrace == nil {
				event.NeuralTrace = &knowledge.ObservationTrace{Stimulus: [][]knowledge.NodeID{ids}}
			}
			event.NeuralTrace.Data = data
		}
		var flatTrace *knowledge.SensoryExperienceTrace
		if feedbackVersion == scopedSensorFeedbackVersion || feedbackVersion == orderedSensorBindingVersion || feedbackVersion >= boundVersion {
			trace := sensorExperienceTrace(sensor, bindings)
			if len(bindings) == 0 {
				trace.Fields = []knowledge.SensoryFieldBinding{{
					// A blank field ID is reserved for the adapter's flat contract.
					// The widths identify the three coordinate sections independently.
					Kind:   fmt.Sprintf("%d/%d/%d", len(sensor.ChannelStates), len(sensor.SpatialCoordinates), len(sensor.TemporalDelta)),
					Values: vector.Values, Population: ids,
				}}
				flatTrace = &trace
			}
			event.observedMeasurements = r.brain.MeasurementFeedback(trace)
		}
		// The durable process record for journaled sensor input is the
		// intent/commit pair, not a second standalone process record.
		output, err := r.cognitiveProcessWithPersistenceLocked(event, false)
		if err != nil {
			r.markRecoveryRequiredLocked()
			return processedSensor{}, fmt.Errorf("%w: sensor cognition: %v", ErrRuntimeRecoveryRequired, err)
		}
		if len(bindings) > 0 {
			err = r.learnSensorFieldsLocked(sensor, bindings, ids, output.PredictionError, feedbackVersion >= boundVersion, output.ErrorStatus)
		} else {
			err = r.learnObservedTransitionLocked(ids, event.Timestamp)
			if err == nil && flatTrace != nil {
				flatTrace.PredictionError = output.PredictionError
				r.brain.RecordSensoryTrace(*flatTrace)
			}
		}
		if err != nil {
			r.markRecoveryRequiredLocked()
			return processedSensor{}, fmt.Errorf("%w: sensor temporal learning: %v", ErrRuntimeRecoveryRequired, err)
		}
		if journaled {
			r.transactionFaultLocked("sensor-after-apply-before-commit")
			commit := LoggedEvent{
				SchemaVersion: EventLogSchemaVersion, BrainIdentity: BrainIdentity, DynamicsEncoding: r.dynamicsEncoding, SurfaceEncoding: r.surfaceEncoding,
				Sequence: output.Sequence, Type: EventTypeSensorCommit,
				Timestamp: sensor.Timestamp.UTC(), IntentHash: intentHash,
			}
			r.decorateCompositionJournalLocked(&commit)
			if err := r.eventLog.Append(commit); err != nil {
				r.markRecoveryRequiredLocked()
				return processedSensor{}, fmt.Errorf("%w: append sensor commit: %v", ErrRuntimeRecoveryRequired, err)
			}
		}
		complete = true
		// Publish only after the complete sensor transition (and any durable
		// commit marker), including temporal learning, has finished.
		if r.telemetry != nil {
			r.publishTelemetryLocked(EventTypeProcess, event.Timestamp, &event, nil, nil, &output.StateDelta, &output.PredictionError)
		}
		similarity := 0.0
		if len(population.Units) > 0 {
			similarity = population.Units[0].Activation
		}
		return processedSensor{output: output, ids: ids, similarity: similarity, bindings: bindings}, nil
	}()
	if err != nil {
		return CognitiveInterpretation{}, err
	}

	interpretation, err := o.Runtime.InterpretCognitive(result.output, Observation{
		Source: sensor.Source, Modality: sensor.Modality,
	})
	if err != nil {
		return CognitiveInterpretation{}, err
	}
	interpretation.GroundedRepresentations = []knowledge.GroundedRepresentation{{
		NodeID: result.ids[0], Population: append([]knowledge.NodeID(nil), result.ids...),
		Similarity: result.similarity, Status: knowledge.GroundingCandidate,
		Source: sensor.Source, Modality: sensor.Modality, Timestamp: sensor.Timestamp.UTC(),
	}}
	if len(result.bindings) > 0 {
		// Preserve adapter indexes without making transport order part of cognition.
		if feedbackVersion >= boundVersion {
			byID := map[string]knowledge.SensoryFieldBinding{}
			for _, b := range result.bindings {
				byID[b.FieldID] = b
			}
			restored := make([]knowledge.SensoryFieldBinding, len(delivery))
			for i, f := range delivery {
				restored[i] = byID[f.FieldID]
			}
			result.bindings = restored
		}
		interpretation.SensorBindings = knowledge.CloneSensoryTrace(knowledge.SensoryExperienceTrace{Fields: result.bindings}).Fields
		interpretation.GroundedRepresentations = nil
		for _, binding := range result.bindings {
			interpretation.GroundedRepresentations = append(interpretation.GroundedRepresentations, knowledge.GroundedRepresentation{
				NodeID: binding.Population[0], Population: append([]knowledge.NodeID(nil), binding.Population...),
				Status: knowledge.GroundingCandidate, Source: sensor.Source, Modality: sensor.Modality, Timestamp: sensor.Timestamp.UTC(),
			})
		}
	}
	return interpretation, nil
}
