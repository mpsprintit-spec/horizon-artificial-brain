//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

// Authentic-runtime research harness. World laws and native numeric readers are
// inherited. Only actual Brain choices select which reader is executed.
import (
	"compress/gzip"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	a "github.com/project-horizon/horizon-core/services/ai/activation"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"io"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"
	"time"
)

func u2Original(t *testing.T) {
	t.Helper()
	if k.Temporal || k.Projection || k.Completion || k.Span || k.PrefixTransitions {
		t.Fatal("only original temporal law is authorized")
	}
	a.Collective = true
}
func u2Env(t *testing.T, r *BrainRuntime) thoughtEnv {
	s := dcHistoricalSpec(t, r, os.Getenv("DC_FIX"))
	return thoughtEnv{base: r, s: s, z: longZeroMask(t, s, r)}
}
func u2Snapshot(t *testing.T, r *BrainRuntime) string {
	b, err := r.brain.CanonicalJSON()
	s1Check(t, err)
	return k.NativeDigest([]any{json.RawMessage(b), r.activation.SnapshotState(), r.evidence.Snapshot(), r.LastSequence()})
}

type u2Read struct {
	Input  handFrame
	Output float64
	Port   []k.NodeID
}
type u2Actual struct {
	World                     cwWorld
	Choice, Executed          int
	Assessment                *k.PredictionAssessment
	Result                    cwResult
	Reads                     []u2Read
	Consequence, Confirmation *k.ObservationTrace
}

// Reuse an exact existing sensor representation when present. Unlike the older
// fixture constructor, the current experiment does not require a new identity
// for a physical channel already represented in an authentic parent.
func u2Init(t *testing.T, e thoughtEnv, r *BrainRuntime) cwPort {
	p := cwPort{odPort: odPort{Stop: e.s.Stop, Order: e.s.Q[6], Distance: e.s.Q[4]}}
	p.Both = append(slices.Clone(p.Order), p.Distance...)
	one := func(index int) []k.NodeID {
		v := make([]float64, 103)
		v[index] = 1
		g, err := r.GroundVectorAt(k.NewNeuralVector(v), propTime(r))
		s1Check(t, err)
		if len(g.Population) != 4 {
			t.Fatal("invalid fixed sensor population", index, g)
		}
		return g.Population
	}
	seen := map[k.NodeID]bool{}
	for i := range p.Bits {
		for j := 0; j < 2; j++ {
			pop := one(2*i + j)
			id := pop[len(pop)-1]
			if seen[id] {
				t.Fatal("noninjective ADC channel", i, j, id)
			}
			seen[id] = true
			p.Bits[i][j] = id
		}
	}
	p.Cue = one(32)
	p.Done = one(33)
	for i := range p.Demand {
		for j := 0; j < 2; j++ {
			p.Demand[i][j] = one(34 + i*2 + j)
		}
	}
	single := func(index int) []k.NodeID { v := one(index); return []k.NodeID{v[len(v)-1]} }
	p.Attempt = [6][]k.NodeID{p.Stop, p.Order, p.Distance, p.Both, single(38), single(39)}
	for i := 0; i < 8; i++ {
		p.Local[i] = single(40 + i)
	}
	for i := 0; i < 3; i++ {
		p.Direction[i] = single(48 + i)
		p.Extent[i] = single(51 + i)
		p.Loss[i] = single(54 + i)
	}
	return p
}

func u2Choice(p cwPort, q *k.PredictionAssessment) int {
	if q == nil || q.Confidence <= ContinuationConfidenceGate {
		return -1
	}
	for i := 0; i < 4; i++ {
		if handIDS(q.NodeIDs, p.Attempt[i]) {
			return i
		}
	}
	return -1
}

// Dataset preparation only: recover authentic antecedents for three existing
// action populations. No target population is appended to an operational cue.
// Donor placement depends on physical trial index, never optimal action.
func u2Donors(t *testing.T, r *BrainRuntime, p cwPort) []*k.ObservationTrace {
	t.Helper()
	var out []*k.ObservationTrace
	for _, target := range [][]k.NodeID{p.Distance, p.Order, p.Stop} {
		var best *k.PatternSynapse
		for _, v := range r.brain.Patterns.All() {
			q := v.Observation
			if q == nil || len(q.Stimulus) != 2 || len(q.Context) == 0 || len(q.Data) != 0 || !handIDS(q.Stimulus[1], target) {
				continue
			}
			if best == nil || v.ID < best.ID {
				best = v
			}
		}
		if best == nil {
			t.Fatal("missing authentic donor antecedent")
		}
		q := best.Observation.Clone()
		q.Stimulus = q.Stimulus[:1]
		out = append(out, q)
	}
	return out
}
func u2Cue(p cwPort, w cwWorld, donors []*k.ObservationTrace) *k.ObservationTrace {
	q := donors[(w.Family+w.Polarity)%len(donors)].Clone()
	q.Context = append([][]k.NodeID{p.Local[w.Family]}, q.Context...)
	q.Data = p.measured(w, p.localized(w)).Data
	return q
}
func u2Execute(t *testing.T, e thoughtEnv, r *BrainRuntime, p cwPort, w cwWorld, choice int, q *k.PredictionAssessment) u2Actual {
	t.Helper()
	z := u2Actual{World: w, Choice: choice, Executed: choice, Assessment: q}
	if z.Executed < 0 {
		z.Executed = 0
	}
	local := w
	local.Pair.O = 0
	local.Pair.D = 0
	input := handFrame{w.Pair.X.A, w.Pair.X.B, 0, 0}
	// Values are computed only when the released native action executes a reader.
	if z.Executed&1 != 0 {
		local.Pair.O = thoughtReader(t, e, r, p.Order, input)
		z.Reads = append(z.Reads, u2Read{input, local.Pair.O, slices.Clone(p.Order)})
	}
	if z.Executed&2 != 0 {
		local.Pair.D = thoughtReader(t, e, r, p.Distance, input)
		z.Reads = append(z.Reads, u2Read{input, local.Pair.D, slices.Clone(p.Distance)})
	}
	z.Result = cwExecute(local, z.Executed)
	z.Consequence = &k.ObservationTrace{Stimulus: [][]k.NodeID{p.effectOf(w, z.Result)}}
	// Each quantity is a physical measurement. Evaluator correctness, distance to
	// goal, rewards, action names and reader IDs never enter these traces.
	for _, v := range []float64{z.Result.Control, z.Result.Opening} {
		z.Consequence.Data = append(z.Consequence.Data, p.encode(v))
	}
	for _, step := range z.Result.Steps {
		for _, v := range []float64{step.State, step.Flow, step.Loss} {
			z.Consequence.Data = append(z.Consequence.Data, p.encode(v))
		}
	}
	z.Confirmation = &k.ObservationTrace{Stimulus: [][]k.NodeID{p.Done}}
	for _, read := range z.Reads { // automatic observation of actual native operations
		z.Confirmation.Data = append(z.Confirmation.Data, p.encode(read.Input[0]), p.encode(read.Input[1]), p.encode(read.Output))
	}
	if len(z.Reads) > 0 {
		z.Confirmation.Stimulus = [][]k.NodeID{p.encode(z.Reads[len(z.Reads)-1].Output)}
	}
	return z
}
func u2Feedback(arm string, z u2Actual) *k.ObservationTrace {
	switch arm {
	case "B":
		return z.Consequence.Clone()
	case "C", "F":
		return z.Confirmation.Clone()
	default:
		q := z.Consequence.Clone()
		q.Data = append(q.Data, k.ClonePopulationFrames(z.Confirmation.Data)...)
		q.Stimulus = append(q.Stimulus, k.ClonePopulationFrames(z.Confirmation.Stimulus)...)
		return q
	}
}
func u2Worlds(t *testing.T, e thoughtEnv, r *BrainRuntime, seed int64, n int) []cwWorld {
	pairs := odStates(seed, (n+3)/4)
	out := make([]cwWorld, n)
	for i := range out {
		p := pairs[i]
		o := .5
		if p.A < p.B {
			o = -.5
		}
		m := odMeasure{X: p, WantO: o, WantD: .55*math.Abs(p.A-p.B) - .20}
		w := cwWorld{Family: i % 6, Mask: (i / 6) % 4, Polarity: i % 4, Pair: m, Initial: .2 + .03*float64(i%4)}
		v := cwDynamics(w, o, math.Abs(p.A-p.B))
		w.Goal = v[2].State
		out[i] = w
	}
	return out
}
func u2Ablate(r *BrainRuntime) func() {
	saved := map[*k.Synapse]*k.ConductanceHistory{}
	for _, node := range r.brain.Registry.Nodes() {
		for _, syn := range node.OutboundAll() {
			if syn.Dynamic.Conductance != nil {
				saved[syn] = syn.Dynamic.Conductance
				syn.Dynamic.Conductance = nil
			}
		}
	}
	patterns := map[*k.PatternSynapse]*k.ConductanceHistory{}
	for _, p := range r.brain.Patterns.All() {
		if p.Conductance != nil {
			patterns[p] = p.Conductance
			p.Conductance = nil
		}
	}
	return func() {
		for s, h := range saved {
			s.Dynamic.Conductance = h
		}
		for p, h := range patterns {
			p.Conductance = h
		}
	}
}
func u2Record(t *testing.T, f *json.Encoder, x any) { t.Helper(); s1Check(t, f.Encode(x)) }

// Lossless archival of the unchanged native JSON format, after round-trip
// runtime restoration. This is backup compression, not a Brain storage law.
func u2Checkpoint(t *testing.T, r *BrainRuntime, path string) {
	t.Helper()
	u2ArchiveCheckpoint(t, r, path, true)
}

func u2ArchiveCheckpoint(t *testing.T, r *BrainRuntime, path string, verifyRuntime bool) {
	t.Helper()
	s1Check(t, r.Checkpoint(path))
	if verifyRuntime {
		restored := l1Load(t, path)
		if u2Snapshot(t, restored) != u2Snapshot(t, r) {
			t.Fatal("checkpoint state differs after restore")
		}
	}
	b, err := os.ReadFile(path)
	s1Check(t, err)
	digest := fmt.Sprintf("%x", sha256.Sum256(b))
	dst, err := os.Create(path + ".gz")
	s1Check(t, err)
	zw, err := gzip.NewWriterLevel(dst, gzip.BestSpeed)
	s1Check(t, err)
	_, err = zw.Write(b)
	s1Check(t, err)
	s1Check(t, zw.Close())
	s1Check(t, dst.Close())
	f, err := os.Open(path + ".gz")
	s1Check(t, err)
	zr, err := gzip.NewReader(f)
	s1Check(t, err)
	h := sha256.New()
	_, err = io.Copy(h, zr)
	s1Check(t, err)
	s1Check(t, zr.Close())
	s1Check(t, f.Close())
	if fmt.Sprintf("%x", h.Sum(nil)) != digest {
		t.Fatal("checkpoint archive differs")
	}
	s1Write(t, path+".manifest.json", map[string]any{"uncompressed_sha256": digest, "uncompressed_bytes": len(b), "native_format_unchanged": true})
	s1Check(t, os.Remove(path))
}
func u2PastActual(t *testing.T, path string) []u2Actual {
	t.Helper()
	f, err := os.Open(path)
	s1Check(t, err)
	defer f.Close()
	d := json.NewDecoder(f)
	var out []u2Actual
	for {
		var row struct {
			Actual u2Actual `json:"actual"`
		}
		err := d.Decode(&row)
		if err == io.EOF {
			break
		}
		s1Check(t, err)
		out = append(out, row.Actual)
	}
	if len(out) != 100 {
		t.Fatal("incomplete factual yoke")
	}
	return out
}

// This reference remains outside the neural observation and feedback path.
func u2MinimumActions(w cwWorld) (int, []int) {
	minReads := 99
	var eligible []int
	w.Pair.O = w.Pair.WantO
	w.Pair.D = w.Pair.WantD
	for action := 0; action < 4; action++ {
		reads := (action & 1) + ((action >> 1) & 1)
		if !cwExecute(w, action).Within || reads > minReads {
			continue
		}
		if reads < minReads {
			minReads = reads
			eligible = nil
		}
		eligible = append(eligible, action)
	}
	return minReads, eligible
}

func u2ReadOnly(t *testing.T, e thoughtEnv, r *BrainRuntime, p cwPort, worlds []cwWorld, at time.Time) []map[string]any {
	before := u2Snapshot(t, r)
	donors := u2Donors(t, r, p)
	var out []map[string]any
	for i, w := range worlds {
		tr := u2Cue(p, w, donors)
		q := r.activation.PreviewLearnedPopulation(tr, at)
		choice := u2Choice(p, q)
		z := u2Execute(t, e, r, p, w, choice, q)
		minReads, _ := u2MinimumActions(w)
		n := (z.Executed & 1) + ((z.Executed >> 1) & 1)
		correct := choice >= 0 && z.Result.Within && n == minReads
		out = append(out, map[string]any{"index": i, "world": w, "trace": tr, "assessment": q, "choice": choice, "actual": z, "correct": correct, "physical_success": z.Result.Within, "minimal_reads": minReads})
	}
	if before != u2Snapshot(t, r) {
		t.Fatal("authentic probe changed parent")
	}
	return out
}

func TestUNCAAuthenticPilot(t *testing.T) {
	u2Original(t)
	cp, root := os.Getenv("DC_CHECK"), os.Getenv("P2_NATIVE_OUT")
	if cp == "" || root == "" {
		t.Skip("requires parent and output")
	}
	s1Check(t, os.MkdirAll(root, 0700))
	r := l1Load(t, cp)
	e := u2Env(t, r)
	p := u2Init(t, e, r)
	donors := u2Donors(t, r, p)
	s1Write(t, filepath.Join(root, "donors.json"), donors)
	s1Write(t, filepath.Join(root, "ports.json"), p)
	s1Check(t, r.Checkpoint(filepath.Join(root, "grounded.json")))
	worlds := u2Worlds(t, e, r, 7130001, 100)
	s1Write(t, filepath.Join(root, "pilot-worlds.json"), worlds)
	now := propTime(r)
	id := "u2-pilot"
	started := time.Now()
	res, _, err := r.Process(Event{ID: id, EpisodeID: id, ResetContext: true, NeuralTrace: p.localized(worlds[0]), TrackContribution: a.DCUse, Timestamp: now, Cycles: 1})
	s1Check(t, err)
	q := r.activation.PredictionAssessment(now, r.dynamicsEncoding)
	choice := u2Choice(p, q)
	z := u2Execute(t, e, r, p, worlds[0], choice, q)
	st := r.activation.SnapshotState()
	pending, ok := st.Pending[id]
	s1Write(t, filepath.Join(root, "pilot.json"), map[string]any{"elapsed_ns": time.Since(started).Nanoseconds(), "result": res, "assessment": q, "actual": z, "capture": r.activation.DCReport(), "pending": pending, "has_pending": ok, "outcome": u2Feedback("D", z)})
	t.Logf("pilot choice=%d capture=%+v origins=%d elapsed=%s", choice, r.activation.DCReport(), len(pending.Group.Edges), time.Since(started))
	// Fresh copy: the historic primer is paired independently with the world.
	r = l1Load(t, filepath.Join(root, "grounded.json"))
	e = u2Env(t, r)
	id = "u2-authentic-pilot"
	started = time.Now()
	res, _, err = r.Process(Event{ID: id, EpisodeID: id, ResetContext: true, NeuralTrace: u2Cue(p, worlds[0], donors), TrackContribution: a.DCUse, Timestamp: now, Cycles: 1})
	s1Check(t, err)
	q = r.activation.PredictionAssessment(now, r.dynamicsEncoding)
	choice = u2Choice(p, q)
	z = u2Execute(t, e, r, p, worlds[0], choice, q)
	pending, ok = r.activation.SnapshotState().Pending[id]
	s1Write(t, filepath.Join(root, "authentic-pilot.json"), map[string]any{"input": u2Cue(p, worlds[0], donors), "elapsed_ns": time.Since(started).Nanoseconds(), "result": res, "assessment": q, "actual": z, "capture": r.activation.DCReport(), "pending": pending, "has_pending": ok})
	t.Logf("historic pilot choice=%d capture=%+v origins=%d elapsed=%s", choice, r.activation.DCReport(), len(pending.Group.Edges), time.Since(started))
}

func TestUNCAAuthenticAccumulation(t *testing.T) {
	u2Accumulate(t, false)
}

func TestUNCAConfirmedAuthenticAccumulation(t *testing.T) {
	u2Accumulate(t, true)
}

func u2Accumulate(t *testing.T, confirmActualUse bool) {
	t.Helper()
	u2Original(t)
	cp, root := os.Getenv("P2_GROUNDED"), os.Getenv("P2_NATIVE_OUT")
	if cp == "" || root == "" {
		t.Skip("requires grounded parent and output")
	}
	s1Check(t, os.MkdirAll(root, 0700))
	parent := l1Load(t, cp)
	e := u2Env(t, parent)
	var p cwPort
	s1Read(t, os.Getenv("P2_PORTS"), &p)
	donors := u2Donors(t, parent, p)
	s1Write(t, filepath.Join(root, "donors.json"), donors)
	// Fixed panels are generated and written before adapting any condition.
	primary := cwWorlds(t, e, parent, 0, 6, 713371)
	held := cwWorlds(t, e, parent, 6, 2, 917397)
	s1Write(t, filepath.Join(root, "primary-worlds.json"), primary)
	s1Write(t, filepath.Join(root, "held-worlds.json"), held)
	sample := map[int]bool{0: true, 1: true, 5: true, 10: true, 25: true, 50: true, 100: true}
	now := propTime(parent)
	seeds := []int64{7130001, 7130002, 7130003}
	for run, seed := range seeds {
		if confirmActualUse {
			if partition := os.Getenv("UNCA_AUDIT_SEED"); partition != "" {
				selected, err := strconv.Atoi(partition)
				if err != nil || selected < 0 || selected >= len(seeds) {
					t.Fatal("UNCA_AUDIT_SEED must select an existing seed index")
				}
				if run != selected {
					continue
				}
			}
		}
		train := u2Worlds(t, e, parent, seed, 100)
		rand.New(rand.NewSource(seed)).Shuffle(len(train), func(i, j int) { train[i], train[j] = train[j], train[i] })
		s1Write(t, filepath.Join(root, fmt.Sprintf("training-%d.json", run)), train)
		var factual []u2Actual
		for _, arm := range []string{"D", "A", "B", "C", "E", "F", "G", "H"} {
			dir := filepath.Join(root, fmt.Sprintf("run-%d-%s", run, arm))
			if _, err := os.Stat(filepath.Join(dir, "complete.json")); err == nil {
				if arm == "D" {
					factual = u2PastActual(t, filepath.Join(dir, "experiences.jsonl"))
				}
				t.Logf("verified completed run=%d arm=%s", run, arm)
				continue
			}
			r := l1Load(t, cp)
			s1Check(t, os.MkdirAll(dir, 0700))
			file, err := os.Create(filepath.Join(dir, "experiences.jsonl"))
			s1Check(t, err)
			enc := json.NewEncoder(file)
			mf, err := os.Create(filepath.Join(dir, "measurements.jsonl"))
			s1Check(t, err)
			measurements := json.NewEncoder(mf)
			measure := func(n int, at time.Time, phase string) {
				identity := u2Snapshot(t, r)
				undo := func() {}
				if arm == "H" {
					undo = u2Ablate(r)
				}
				for _, panel := range []struct {
					Name   string
					Worlds []cwWorld
				}{{"primary", primary}, {"held", held}} {
					rows := u2ReadOnly(t, e, r, p, panel.Worlds, at)
					u2Record(t, measurements, map[string]any{"n": n, "phase": phase, "panel": panel.Name, "rows": rows})
				}
				undo()
				if identity != u2Snapshot(t, r) {
					t.Fatal("ablated probes changed parent")
				}
				state := r.activation.SnapshotState()
				b, err := json.Marshal(state.CreditReceipts)
				s1Check(t, err)
				brain, err := r.brain.CanonicalJSON()
				s1Check(t, err)
				u2Record(t, measurements, map[string]any{"resource": true, "n": n, "phase": phase, "brain_bytes": len(brain), "receipts": len(state.CreditReceipts), "receipt_bytes": len(b), "patterns": len(r.brain.Patterns.All()), "pending": len(state.Pending)})
				// Every measurement point of the first sequence, and all final sequences,
				// can be restored independently without replaying the probes.
				if (run == 0 && phase == "immediate") || n == 100 {
					path := filepath.Join(dir, fmt.Sprintf("checkpoint-%03d-%s.json", n, phase))
					u2ArchiveCheckpoint(t, r, path, !confirmActualUse || n == 100)
				}
			}
			measure(0, now, "immediate")
			for i, w := range train {
				at := now.Add(time.Duration(i) * 5 * time.Minute)
				id := fmt.Sprintf("u2-%d-%s-%03d", run, arm, i)
				res, _, err := r.Process(Event{ID: id, EpisodeID: id, ResetContext: true, NeuralTrace: u2Cue(p, w, donors), TrackContribution: a.DCUse, Timestamp: at, Cycles: 1})
				s1Check(t, err)
				q := r.activation.PredictionAssessment(at, r.dynamicsEncoding)
				z := u2Execute(t, e, r, p, w, u2Choice(p, q), q)
				if arm == "D" {
					factual = append(factual, z)
				}
				delivered := z
				if arm == "E" {
					if len(factual) != 100 {
						t.Fatal("no complete factual yoke")
					}
					delivered = factual[(i+1)%100]
				}
				tr := u2Feedback(arm, delivered)
				pending, has := r.activation.SnapshotState().Pending[id]
				bind := has && arm != "A" && arm != "F" && arm != "G"
				fbID := ""
				var received []k.NodeID
				var actualReception []k.NodeID
				if z.Choice >= 0 {
					// The adapter executed this released population. An absent
					// release uses the apparatus default and acknowledges none.
					actualReception = z.Assessment.NodeIDs
				}
				matched := has && r.activation.ConfirmedConsumption(id, actualReception)
				if confirmActualUse {
					bind = bind && matched
				}
				if bind {
					fbID = id
					received = pending.Output
					if confirmActualUse {
						received = actualReception
					}
				}
				if arm != "A" {
					episode := id
					if confirmActualUse {
						episode += "-physical"
					}
					_, _, err = r.Process(Event{ID: id + "-feedback", EpisodeID: episode, ResetContext: confirmActualUse, NeuralTrace: tr, ObservedFeedbackTo: fbID, ConsumedPopulation: received, Timestamp: at.Add(time.Second), Cycles: 1, Source: "actual-apparatus"})
					s1Check(t, err)
				}
				st := r.activation.SnapshotState()
				var receipt *a.DCReceipt
				if bind && len(st.CreditReceipts) > 0 {
					v := st.CreditReceipts[len(st.CreditReceipts)-1]
					if v.Producer == id {
						receipt = &v
					}
				}
				u2Record(t, enc, map[string]any{"n": i + 1, "input": u2Cue(p, w, donors), "result": res, "actual": z, "delivered": delivered, "after_encoding": tr, "has_pending": has, "pending": pending, "requested_binding": bind, "actual_reception": actualReception, "reception_matches": matched,
					"receipt": receipt, "capture": r.activation.DCReport(), "sequence": r.LastSequence()})
				if sample[i+1] {
					measure(i+1, at.Add(2*time.Second), "immediate")
				}
			}
			measure(100, now.Add(100*5*time.Minute+24*time.Hour), "24h")
			_, _, err = r.Process(Event{ID: fmt.Sprintf("u2-%d-%s-unrelated", run, arm), EpisodeID: "separate-context", ResetContext: true, NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{p.Local[7]}}, Timestamp: now.Add(100*5*time.Minute + 25*time.Hour), Cycles: 1})
			s1Check(t, err)
			measure(100, now.Add(100*5*time.Minute+25*time.Hour+time.Second), "after-other-context")
			s1Check(t, file.Close())
			s1Check(t, mf.Close())
			s1Write(t, filepath.Join(dir, "complete.json"), map[string]any{"run": run, "arm": arm, "experiences": 100, "sequence": r.LastSequence(), "parent": cp})
			t.Logf("finished run=%d arm=%s sequence=%d", run, arm, r.LastSequence())
		}
	}
}

// A–E1 and historical numeric/L1/STOP panels can be run on a detached candidate.
func TestUNCAAuthenticRetention(t *testing.T) {
	u2Original(t)
	cp, out := os.Getenv("P2_RETENTION"), os.Getenv("P2_NATIVE_OUT")
	if cp == "" || out == "" {
		t.Skip()
	}
	s1Check(t, os.MkdirAll(out, 0700))
	r := l1Load(t, cp)
	dcHistoricalLoaded(t, r, os.Getenv("DC_FIX"), out)
	pop := s1Pop(t, os.Getenv("DC_FIX"))
	s1Write(t, filepath.Join(out, "ae.json"), map[string]any{"ad": e1Retention(t, cp, pop), "e1": e1Measure(t, cp, pop)})
}

// Post-baseline causal diagnosis. The pattern-credit ablation changes only the
// saved prior prediction's pattern-credit map, never a weight or learning law.
// A separate physical observation uses the already existing episode boundary;
// the UNCA receipt continues to bind to the real earlier internal use.
func TestUNCAConsequenceBoundary(t *testing.T) {
	u2Original(t)
	cp, root := os.Getenv("P2_GROUNDED"), os.Getenv("P2_NATIVE_OUT")
	if cp == "" || root == "" {
		t.Skip("requires grounded parent")
	}
	s1Check(t, os.MkdirAll(root, 0700))
	parent := l1Load(t, cp)
	e := u2Env(t, parent)
	var p cwPort
	s1Read(t, os.Getenv("P2_PORTS"), &p)
	donors := u2Donors(t, parent, p)
	train := u2Worlds(t, e, parent, 7130001, 100)
	rand.New(rand.NewSource(7130001)).Shuffle(len(train), func(i, j int) { train[i], train[j] = train[j], train[i] })
	primary := cwWorlds(t, e, parent, 0, 6, 713371)
	held := cwWorlds(t, e, parent, 6, 2, 917397)
	now := propTime(parent)
	s1Write(t, filepath.Join(root, "training.json"), train)
	s1Write(t, filepath.Join(root, "primary-worlds.json"), primary)
	s1Write(t, filepath.Join(root, "held-worlds.json"), held)
	var separated []u2Actual
	for _, condition := range []string{"ordinary", "pattern-credit-ablated", "separate", "separate-unbound", "separate-swapped"} {
		r := l1Load(t, cp)
		dir := filepath.Join(root, condition)
		s1Check(t, os.MkdirAll(dir, 0700))
		f, err := os.Create(filepath.Join(dir, "experiences.jsonl"))
		s1Check(t, err)
		enc := json.NewEncoder(f)
		mf, err := os.Create(filepath.Join(dir, "measurements.jsonl"))
		s1Check(t, err)
		measurements := json.NewEncoder(mf)
		measure := func(n int, at time.Time, phase string) {
			for _, panel := range []struct {
				Name   string
				Worlds []cwWorld
			}{{"primary", primary}, {"held", held}} {
				u2Record(t, measurements, map[string]any{"n": n, "phase": phase, "panel": panel.Name, "rows": u2ReadOnly(t, e, r, p, panel.Worlds, at)})
			}
			if n == 100 && condition == "separate" {
				before := u2Snapshot(t, r)
				undo := u2Ablate(r)
				u2Record(t, measurements, map[string]any{"n": n, "phase": phase, "panel": "primary-ablated", "rows": u2ReadOnly(t, e, r, p, primary, at)})
				undo()
				if before != u2Snapshot(t, r) {
					t.Fatal("ablated boundary probe mutated parent")
				}
			}
		}
		measure(0, now, "immediate")
		for i, w := range train {
			at := now.Add(time.Duration(i) * 5 * time.Minute)
			id := fmt.Sprintf("u2-boundary-%s-%03d", condition, i)
			_, _, err := r.Process(Event{ID: id, EpisodeID: id, ResetContext: true, NeuralTrace: u2Cue(p, w, donors), TrackContribution: a.DCUse, Timestamp: at, Cycles: 1})
			s1Check(t, err)
			q := r.activation.PredictionAssessment(at, r.dynamicsEncoding)
			z := u2Execute(t, e, r, p, w, u2Choice(p, q), q)
			if condition == "separate" {
				separated = append(separated, z)
			}
			delivered := z
			if condition == "separate-swapped" {
				if len(separated) != 100 {
					t.Fatal("no separated factual yoke")
				}
				delivered = separated[(i+1)%100]
			}
			tr := u2Feedback("D", delivered)
			st := r.activation.SnapshotState()
			pending, has := st.Pending[id]
			bind := has && condition != "separate-unbound"
			fbID := ""
			var consumed []k.NodeID
			if bind {
				fbID = id
				consumed = pending.Output
			}
			// Record the exact same active prior before the surgical ablation.
			prior := st.ObservationPrediction.Clone()
			if condition == "pattern-credit-ablated" && st.ObservationPrediction != nil {
				st.ObservationPrediction.Patterns = nil
				r.activation.RestoreState(st)
			}
			var before []any
			for _, v := range r.brain.Patterns.All() {
				if prior != nil && prior.Patterns[v.ID] > 0 {
					before = append(before, map[string]any{"id": v.ID, "weight": v.Weight, "confidence": v.Confidence, "credit": prior.Patterns[v.ID], "result": v.Result})
				}
			}
			separate := condition == "separate" || condition == "separate-unbound" || condition == "separate-swapped"
			episode := id
			if separate {
				episode = id + "-physical"
			}
			_, _, err = r.Process(Event{ID: id + "-feedback", EpisodeID: episode, ResetContext: separate, NeuralTrace: tr, ObservedFeedbackTo: fbID, ConsumedPopulation: consumed, Timestamp: at.Add(time.Second), Cycles: 1, Source: "actual-apparatus"})
			s1Check(t, err)
			var after []any
			for _, v := range r.brain.Patterns.All() {
				if prior != nil && prior.Patterns[v.ID] > 0 {
					after = append(after, map[string]any{"id": v.ID, "weight": v.Weight, "confidence": v.Confidence, "result": v.Result})
				}
			}
			u2Record(t, enc, map[string]any{"n": i + 1, "at": at, "input": u2Cue(p, w, donors), "actual": z, "delivered": delivered, "feedback": tr, "prior_prediction": prior, "active_patterns_before": before, "active_patterns_after": after, "has_pending": has, "bound": bind, "pending": pending, "capture": r.activation.DCReport()})
			if i+1 == 1 || i+1 == 5 || i+1 == 10 || i+1 == 25 || i+1 == 50 || i+1 == 100 {
				measure(i+1, at.Add(2*time.Second), "immediate")
			}
		}
		measure(100, now.Add(100*5*time.Minute+24*time.Hour), "24h")
		path := filepath.Join(dir, "candidate.json")
		u2Checkpoint(t, r, path)
		s1Check(t, f.Close())
		s1Check(t, mf.Close())
		t.Logf("boundary complete %s", condition)
	}
}

func TestUNCAStoredSignalUse(t *testing.T) {
	u2Original(t)
	cp, root := os.Getenv("P2_RETENTION"), os.Getenv("P2_NATIVE_OUT")
	if cp == "" || root == "" {
		t.Skip("requires bound authentic candidate")
	}
	s1Check(t, os.MkdirAll(root, 0700))
	r := l1Load(t, cp)
	before := u2Snapshot(t, r)
	e := u2Env(t, r)
	var p cwPort
	s1Read(t, os.Getenv("P2_PORTS"), &p)
	donors := u2Donors(t, r, p)
	st := r.activation.SnapshotState()
	edges := map[k.ConductedEdge]bool{}
	var stored []any
	for _, receipt := range st.CreditReceipts {
		for _, edge := range receipt.Pending.Group.Edges {
			edges[edge] = true
			syn := r.brain.ConductedSynapse(edge)
			if syn == nil {
				t.Fatal("missing credited edge")
			}
			gain := r.brain.Patterns.SynapticGain(syn.Dynamic.Conductance, receipt.Pending.Cue, k.SensoryContext(receipt.Pending.Cue), func(k.ContributionGroup) bool { return true }, func(f []k.NodeID) float64 { return r.brain.LocalAlignment(edge.Target, f) })
			var projection []float64
			for _, stream := range [][][]k.NodeID{receipt.Consequence.Stimulus, receipt.Consequence.Context, receipt.Consequence.Data} {
				for _, f := range stream {
					projection = append(projection, r.brain.LocalAlignment(edge.Target, f))
				}
			}
			stored = append(stored, map[string]any{"producer": receipt.Producer, "edge": edge, "cue": receipt.Pending.Cue, "consequence": receipt.Consequence, "local_projection": projection, "gain_with_all_groups_ready": gain, "pattern_recipients": receipt.Pending.Group.Patterns})
		}
	}
	patterns := 0
	for _, q := range r.brain.Patterns.All() {
		if q.Conductance != nil {
			patterns++
		}
	}
	var probes []any
	worlds := append(cwWorlds(t, e, r, 0, 6, 713371), cwWorlds(t, e, r, 6, 2, 917397)...)
	for i, w := range worlds {
		cue := u2Cue(p, w, donors)
		for edge := range edges {
			syn := r.brain.ConductedSynapse(edge)
			gain := r.brain.Patterns.SynapticGain(syn.Dynamic.Conductance, cue, k.SensoryContext(cue), func(k.ContributionGroup) bool { return true }, func(f []k.NodeID) float64 { return r.brain.LocalAlignment(edge.Target, f) })
			probes = append(probes, map[string]any{"index": i, "edge": edge, "cue": cue, "gain_with_all_groups_ready": gain})
		}
	}
	s1Write(t, filepath.Join(root, "stored-signal-use.json"), map[string]any{"receipts": len(st.CreditReceipts), "credited_physical_relations": len(edges), "patterns_with_conductance": patterns, "stored": stored, "novel_probes": probes, "scope": "always-ready callback is a conservative upper envelope for binding eligibility; a unit gain here cannot be made nonunit by further group-readiness filtering"})
	if before != u2Snapshot(t, r) {
		t.Fatal("stored signal audit changed candidate")
	}
}

// Advance the actual native runtime clock with a real unrelated observation;
// this supplements the read-only future-time probes with passive memory and
// context dynamics actually applied on a detached candidate.
func TestUNCADelayedContext(t *testing.T) {
	u2Original(t)
	cp, root := os.Getenv("P2_RETENTION"), os.Getenv("P2_NATIVE_OUT")
	if cp == "" || root == "" {
		t.Skip("requires candidate")
	}
	s1Check(t, os.MkdirAll(root, 0700))
	r := l1Load(t, cp)
	parent := l1Load(t, os.Getenv("P2_GROUNDED"))
	at := propTime(parent).Add(100*5*time.Minute + 25*time.Hour)
	var p cwPort
	s1Read(t, os.Getenv("P2_PORTS"), &p)
	_, _, err := r.Process(Event{ID: "u2-delayed-actual-observation", EpisodeID: "unrelated-physical-context", ResetContext: true, NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{p.Local[7]}}, Timestamp: at, Cycles: 1})
	s1Check(t, err)
	e := u2Env(t, r)
	s1Write(t, filepath.Join(root, "primary.json"), u2ReadOnly(t, e, r, p, cwWorlds(t, e, r, 0, 6, 713371), at.Add(time.Second)))
	s1Write(t, filepath.Join(root, "held.json"), u2ReadOnly(t, e, r, p, cwWorlds(t, e, r, 6, 2, 917397), at.Add(time.Second)))
	u2Checkpoint(t, r, filepath.Join(root, "candidate.json"))
}
