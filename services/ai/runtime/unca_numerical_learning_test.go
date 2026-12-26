//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

const uncaObservationContext = "reservoir-compensator"

var uncaArms = []string{"A", "B", "C", "D", "E", "F", "G", "H"}

type uncaEducationArm struct {
	name           string
	wal            *EventLog
	runtime        *BrainRuntime
	session        *ucNumericalSession
	prior          *ucNumericalOutcome
	pending        []k.NObservation
	digests        []string
	trace          *json.Encoder
	accepted       int
	rejected       int
	learned        int
	usedSources    int
	pendingSources int
}

type uncaStageRecord struct {
	Stage, Revision, Accepted, Rejected, Learned, UsedSources int
	Checkpoint                                                string
	Development                                               uncaNumericalScore
	Diagnosis                                                 *CompositionLearningReceipt
	BindingNS, LearnNS                                        int64
}

type uncaNumericalResults struct {
	Initial    string
	Best, End  int
	Studies    map[string][]uncaStageRecord
	Held       map[string]uncaNumericalScore
	StopReason string
}

func uncaAction(row phase2CoupledRow, run NumericalExecution, cmd *ucNumericalCommand, at time.Time,
	step time.Duration) (phase3Consequence, ucNumericalOutcome, phase2Calorimetry) {
	meter := phase2Calorimeter(row)
	var read *k.CompositionReadout
	if run.Status == "complete" && len(run.Conclusions) == 1 {
		read = run.Invocations[run.Conclusions[0]].Read
	}
	physical := phase3Apply(read, meter)
	if !physical.Actuated {
		return physical, ucNumericalOutcome{}, meter
	}
	if cmd == nil {
		i := run.Conclusions[0]
		fact := run.Invocations[i].Fact
		cmd = &ucNumericalCommand{Episode: run.ObservationID, Context: run.ContextID, Brain: run.BrainIdentity,
			Revision: run.FinalRevision, Conclusion: i, ObservedAt: fact.ObservedAt, ProducedAt: fact.ProducedAt,
			Value: fact.Value, AbsError: fact.AbsError}
	}
	// The meter reads the compensator's remaining load after the actual
	// command. The observed target can be reconstructed from applied+residual.
	action := ucNumericalActuation{Command: *cmd, ID: row.ID + "/actuation", Device: "reservoir-compensator",
		Applied: physical.Applied, At: at.Add(step)}
	return physical, ucNumericalOutcome{Action: action, SampleID: row.ID + "/post-actuation-meter",
		At: at.Add(step * 2), Residual: physical.Residual}, meter
}

func uncaBoundObservation(r *BrainRuntime, rowID string, evidence ucNumericalEvidence, outcome ucNumericalOutcome,
	precision float64) k.NObservation {
	in := evidence.Input
	in.Words = [][]float64{r.brain.DirectHandoffPrototype(evidence.Receiver.Reader)}
	in.RequiredPrecision = &precision
	return k.NObservation{Input: in, Outcome: outcome.Residual + outcome.Action.Applied, ObservedAt: outcome.At, EpisodeID: rowID}
}

func uncaLocalObservation(s phase3Study, rowID string, meter phase2Calorimetry,
	outcome ucNumericalOutcome, meterSide float64, precision float64) k.NObservation {
	measured := NumericalFrame{Values: []float64{meter.Temperature, meter.Volume - 1.2}, At: outcome.Action.At}
	input := numericalTransitionInput(phase2CoupledDomain(s.d, false), 0, measured, nil, []float64{meterSide}, &precision)
	return k.NObservation{Input: input, Outcome: outcome.Residual + outcome.Action.Applied, ObservedAt: outcome.At, EpisodeID: rowID}
}

func (p *uncaEducationArm) observe(t *testing.T, u uncaNumericalStudy, s phase3Study, x phase3Fixture,
	row phase2CoupledRow, at time.Time) int64 {
	t.Helper()
	r := p.runtime
	req := uncaNumericalPacket(s, x, r, phase3CalRow(row), uncaObservationContext, at)
	var run NumericalExecution
	var cmd *ucNumericalCommand
	var err error
	if p.session == nil {
		run, err = r.ExecuteLearnedNumerical(req)
	} else {
		run, cmd, err = p.session.execute(req)
	}
	s1Check(t, err)
	actuated, outcome, meter := uncaAction(row, run, cmd, at, time.Duration(s.d.StepMS)*time.Millisecond)
	record := map[string]any{"case": row, "execution": run, "action": actuated, "physical": meter}
	defer func() { s1Check(t, p.trace.Encode(record)) }()
	if !actuated.Actuated {
		return 0
	}
	start := time.Now()
	var receipt *ucNumericalReceipt
	if cmd != nil {
		s1Check(t, p.session.acknowledge(outcome.Action))
		switch p.name {
		case "C":
			record["bound_use"] = outcome.Action
			p.accepted++
			p.session.discard(row.ID)
		case "E":
			if p.prior != nil {
				got, err := p.session.observe(*p.prior)
				if err == nil {
					t.Fatalf("unrelated observed consequence was bound: %+v", got)
				}
				record["submitted_donor"], record["rejected"] = p.prior, err.Error()
				p.rejected++
			}
			p.prior = &outcome
			p.session.discard(row.ID)
		default:
			valid, err := p.session.observe(outcome)
			s1Check(t, err)
			p.accepted++
			receipt = &valid
			record["receipt"] = valid
		}
	}
	bindingNS := time.Since(start).Nanoseconds()
	switch p.name {
	case "B", "H":
		p.pending = append(p.pending, uncaLocalObservation(s, row.ID, meter, outcome, row.Fluid.Meter, u.design.Tolerance))
	case "D":
		if receipt == nil {
			break
		}
		p.pending = append(p.pending, uncaBoundObservation(r, row.ID, receipt.Evidence, receipt.Outcome, u.design.Tolerance))
		p.digests = append(p.digests, receipt.Digest)
		p.pendingSources += len(receipt.Evidence.Sources)
	case "G":
		record["observed_feedback"] = outcome
		evidence, err := ucUsedNumerical(run, run.Conclusions[0])
		s1Check(t, err)
		p.pending = append(p.pending, uncaBoundObservation(r, row.ID, evidence, outcome, u.design.Tolerance))
	case "C", "F":
		// The ordinary ordered learner can retain the actually used sequence
		// without a calorimetric target. It receives no preferred reader.
		evidence, err := ucUsedNumerical(run, run.Conclusions[0])
		s1Check(t, err)
		frames := make([][]k.NodeID, 0, len(evidence.Sources)+1)
		for _, source := range evidence.Sources {
			frames = append(frames, source.Fact.Reader)
		}
		frames = append(frames, evidence.Receiver.Reader)
		x := learning.Experience{NeuralSequence: frames,
			NeuralContext: [][]k.NodeID{run.Invocations[run.Conclusions[0]].FrameAddress}, Timestamp: outcome.Action.At,
			Reliability: 1, EpisodeID: row.ID, ExperienceID: "used/" + row.ID, IndependenceGroup: row.ID,
			Source: "observed-numerical-use", CausalGroup: "numerical-read-sequence"}
		if cmd != nil {
			x.CausalLink = cmd.Digest
		}
		_, err = r.LearnExperience(x, outcome.Action.At)
		s1Check(t, err)
		record["experience"] = x
	}
	return bindingNS
}

func (p *uncaEducationArm) teach(t *testing.T, n int, at time.Time, sparse bool) *CompositionLearningReceipt {
	t.Helper()
	if len(p.pending) < 8 {
		return nil
	}
	// Each tranche supplies fresh episodes. The validation rows are fixed
	// by position and never drawn from the development or held panels.
	batch := k.NResolutionLesson{}
	var lastObservation time.Time
	for i, x := range p.pending {
		if x.ObservedAt.After(lastObservation) {
			lastObservation = x.ObservedAt
		}
		if i%3 == 1 {
			batch.Check = append(batch.Check, x)
		} else {
			batch.Fit = append(batch.Fit, x)
		}
	}
	if len(batch.Check) < 4 {
		i := len(batch.Fit) - 1
		batch.Check = append(batch.Check, batch.Fit[i])
		batch.Fit = batch.Fit[:i]
	}
	if sparse {
		batch.Proposal = &k.NMetricProposalConfig{Protocol: k.NMetricBoundedV1,
			Strategy: k.NSparsePrecisionResearchV1, PreserveShared: true}
	}
	group := "observed-numerical-compensator"
	if len(p.digests) != 0 {
		group = "consumed:" + k.NativeDigest(p.digests)
	}
	id := fmt.Sprintf("unca-numerical-%s-%03d", p.name, n)
	e := k.CompositionExposure{ID: id, Source: "observed-compensator-output", EpisodeID: id,
		IndependenceGroup: id, CausalGroup: group, Reliability: 1, Input: batch.Fit[0].Input,
		// A delayed batch commit does not refresh the instrument scene.
		After: numericalScene(lastObservation), Motor: []float64{0, 0, 0, 0}, Resolution: &batch}
	_, receipt, err := p.runtime.LearnCompositionWithDiagnosis(e, at)
	s1Check(t, err)
	if receipt != nil && receipt.Diagnosis.Committed {
		p.learned++
	}
	s1Check(t, p.trace.Encode(map[string]any{"stage": n, "receipt_digests": p.digests, "native_exposure": e, "diagnosis": receipt}))
	p.usedSources += p.pendingSources
	p.pendingSources = 0
	p.pending = nil
	p.digests = nil
	return receipt
}

func uncaCompress(t *testing.T, path string) string {
	t.Helper()
	cmd := exec.Command("zstd", "-q", "-3", "--rm", path)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("checkpoint compression: %v: %s", err, out)
	}
	return path + ".zst"
}

func uncaRestore(t *testing.T, archive, output string) {
	t.Helper()
	command := exec.Command("zstd", "-q", "-d", "-f", archive, "-o", output)
	if out, err := command.CombinedOutput(); err != nil {
		t.Fatalf("checkpoint restoration: %v: %s", err, out)
	}
}

func TestUNCANumericalLearning(t *testing.T) {
	u := uncaNumericalSetup(t)
	parent := uncaLoad(t, u.base)
	at := parent.nowLocked().Add(time.Minute)
	train, dev, held := u.rows(t, "train"), u.rows(t, "development"), u.rows(t, "held")
	baseScore := uncaNumericalScoreAt(t, u, u.base, dev, "initial", "reservoir-development", at, nil)
	s, x := u.fixture(t, parent)
	results := uncaNumericalResults{Initial: filepath.Base(u.base), Studies: map[string][]uncaStageRecord{},
		Held: map[string]uncaNumericalScore{}}
	var arms []*uncaEducationArm
	for _, name := range uncaArms {
		r := uncaLoad(t, u.base)
		dir := filepath.Join(u.study.p.out, name)
		s1Check(t, os.MkdirAll(dir, 0700))
		walPath := filepath.Join(dir, "education.wal")
		wal, err := OpenEventLog(walPath)
		s1Check(t, err)
		t.Cleanup(func() { s1Check(t, wal.Close()) })
		r.SetEventLog(wal)
		arm := &uncaEducationArm{name: name, runtime: r,
			wal: wal, trace: phase3Trace(t, filepath.Join(dir, "episodes.jsonl"))}
		if slices.Contains([]string{"C", "D", "E", "H"}, name) {
			arm.session = ucNewNumerical(r)
		}
		arms = append(arms, arm)
		results.Studies[name] = []uncaStageRecord{{Checkpoint: results.Initial, Development: baseScore, Revision: int(r.LastSequence())}}
	}
	seen := 0
	best := baseScore
	devTrace := phase3Trace(t, filepath.Join(u.study.p.out, "development.jsonl"))
	for _, n := range u.design.Stages[1:] {
		checkAt := at.Add(time.Duration((n+1)*3) * time.Second)
		for _, arm := range arms {
			var bindingNS int64
			for i := seen; i < n; i++ {
				bindingNS += arm.observe(t, u, s, x, train[i], at.Add(time.Duration(i*3)*time.Second))
			}
			start := time.Now()
			var diagnosis *CompositionLearningReceipt
			if slices.Contains(u.design.StageEnds, n) {
				diagnosis = arm.teach(t, n, checkAt, n >= 25)
			}
			learnNS := time.Since(start).Nanoseconds()
			file := filepath.Join(u.study.p.out, arm.name, fmt.Sprintf("stage-%03d.json", n))
			arm.runtime.SetEventLog(nil)
			heatCheckpoint(t, arm.runtime, file, checkAt)
			arm.runtime.SetEventLog(arm.wal)
			score := uncaNumericalScoreAt(t, u, file, dev, fmt.Sprintf("%s-%03d", arm.name, n),
				"reservoir-development", checkAt, devTrace)
			checkpoint := uncaCompress(t, file)
			result := uncaStageRecord{Stage: n, Revision: int(arm.runtime.LastSequence()), Accepted: arm.accepted,
				Rejected: arm.rejected, Learned: arm.learned, UsedSources: arm.usedSources,
				Checkpoint: filepath.Base(checkpoint), Development: score, Diagnosis: diagnosis, BindingNS: bindingNS, LearnNS: learnNS}
			results.Studies[arm.name] = append(results.Studies[arm.name], result)
			t.Logf("arm %s n=%d, development=%d/%d MAE %.8f, accepted=%d used=%d native commits=%d",
				arm.name, n, score.Correct, score.Total, score.MAE, arm.accepted, arm.usedSources, arm.learned)
			if arm.name == "D" && score.Actuated == baseScore.Actuated && score.HistoricalCorrect >= baseScore.HistoricalCorrect &&
				score.MAE < best.MAE-u.design.Epsilon {
				best = score
				results.Best = n
			}
		}
		seen, results.End = n, n
		s1Write(t, filepath.Join(u.study.p.out, "learning-progress.json"), results)
		if n == u.design.MaxWithoutLearning && (results.Best == 0 || results.Best < n) {
			results.StopReason = "no further development improvement at the frozen 50-episode gate"
			break
		}
	}
	if results.StopReason == "" {
		results.StopReason = "frozen curriculum exhausted"
	}
	for _, arm := range arms {
		for _, stage := range results.Studies[arm.name] {
			if stage.Stage != results.Best && stage.Stage != results.End {
				continue
			}
			path := u.base
			if stage.Stage > 0 {
				path = filepath.Join(t.TempDir(), "selected.json")
				uncaRestore(t, filepath.Join(u.study.p.out, arm.name, stage.Checkpoint), path)
			}
			label := fmt.Sprintf("%s-%03d", arm.name, stage.Stage)
			trace := phase3Trace(t, filepath.Join(u.study.p.out, "held-"+label+".jsonl"))
			results.Held[label] = uncaNumericalScoreAt(t, u, path, held, label, "reservoir-held",
				at.Add(time.Duration((results.End+2)*3)*time.Second), trace)
			if stage.Stage > 0 {
				s1Check(t, os.Remove(path))
			}
		}
	}
	s1Write(t, filepath.Join(u.study.p.out, "learning.json"), results)
}
