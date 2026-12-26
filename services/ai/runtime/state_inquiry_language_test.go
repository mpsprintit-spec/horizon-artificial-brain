//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"cmp"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

func TestHorizonStateInquiryLanguage(t *testing.T) {
	_, out, parent, arm := stateInquiryConfig(t)
	path := stateInquiryCandidate(out, parent, arm)
	r := uncaLoad(t, path)
	at := r.nowLocked().Add(time.Second)
	annotations := r.brain.SurfaceAnnotationsSnapshot()
	var surfaces []string
	for _, a := range annotations {
		if k.CanonicalSurfaceModality(a.Modality) == "language" {
			surfaces = append(surfaces, a.Surface)
		}
	}
	slices.Sort(surfaces)
	surfaces = slices.Compact(surfaces)
	type reading struct {
		Text     string
		Nodes    []k.NodeID
		Modality string
	}
	var decoded []reading
	var scoped []string
	errors := map[string]int{}
	count := 0
	for _, p := range r.brain.ProjectionPopulations {
		if len(p.Units) == 0 || len(p.Units) > k.MaxSpellingPopulation {
			continue
		}
		count++
		nodes := make([]k.NodeID, len(p.Units))
		for i, unit := range p.Units {
			nodes[i] = unit.NodeID
		}
		var modality string
		if p.Scope != nil {
			modality = p.Scope.Modality
			if modality == gapModality && strings.HasPrefix(p.Scope.Field, "utterance/") {
				scoped = append(scoped, strings.TrimPrefix(p.Scope.Field, "utterance/"))
			}
		}
		spelling, err := r.ReadLearnedSpelling(nodes)
		if err != nil {
			errors[err.Error()]++
			continue
		}
		if spelling.Status == k.SpellingDecoded {
			decoded = append(decoded, reading{spelling.Text, nodes, modality})
		}
	}
	slices.SortFunc(decoded, func(a, b reading) int { return cmp.Compare(a.Text, b.Text) })
	slices.Sort(scoped)
	scoped = slices.Compact(scoped)
	model := os.Getenv("HORIZON_DIALOGUE_MODEL")
	if model == "" {
		t.Fatal("historical dialogue codec is required for comparison")
	}
	var codec DialogueCodec
	s1Read(t, filepath.Join(model, "codec.json"), &codec)
	// Alone, a historical numeric slot is an address. A lexical head must
	// accept a readout on the candidate itself to show registered knowledge.
	type lexicalRead struct {
		Form     string
		Accepted []bool
	}
	var lexical []lexicalRead
	for _, token := range codec.Input {
		row := lexicalRead{Form: token.Form}
		for head := 0; head < DialogueLexicalHeads; head++ {
			accepted := false
			if r.composition != nil {
				input := DialogueNumericInput(head, map[int]float64{token.Slot: 1}, at, dialoguePrecision)
				result, err := r.brain.ReadComposition(r.composition.Config, input, at)
				s1Check(t, err)
				accepted = result.Accepted && result.NResolution != nil
			}
			row.Accepted = append(row.Accepted, accepted)
		}
		lexical = append(lexical, row)
	}
	var fixture GroundedDialogueRequest
	s1Read(t, filepath.Join(model, "request.json"), &fixture)
	fixture.At, fixture.Room.ObservedAt, fixture.Room.PreviousAt = at, at.Add(-time.Second), at.Add(-time.Minute)
	var dialog []map[string]any
	for _, text := range []string{"Bagaimana keadaan lampu?", "Apakah lampu menyala?", "Gimana keadaan lampu?", "Berapa massanya?"} {
		fixture.Text = text
		result, err := r.ReadGroundedDialogue(codec, fixture)
		s1Check(t, err)
		dialog = append(dialog, map[string]any{"text": text, "output": result})
	}
	// Each form is heard alone after the main state-only tests. The result may
	// expose a learned association, but there is no gold scene or request here.
	type formProbe struct {
		Form      string
		Questions []gapQuestion
		Selected  []k.NodeID
	}
	var formTests []formProbe
	for i, word := range scoped {
		frame := gapFrame(fmt.Sprintf("inquiry-lexical/%d", i), "inquiry-lexical", at.Add(time.Duration(i)*time.Second),
			[]SensorField{gapField("utterance/"+word, .8)})
		result := idtObservation(t, r, frame)
		formTests = append(formTests, formProbe{word, gapDecode(r, result.Answer.NodeIDs), result.Answer.NodeIDs})
	}
	s1Write(t, filepath.Join(out, "language-audit.json"), map[string]any{"checkpoint": path, "sequence": r.LastSequence() - uint64(len(formTests)),
		"language_annotations": surfaces, "tested_populations": count, "native_spelling": decoded, "spelling_errors": errors,
		"question_form_populations": scoped, "historical_lexical_heads": lexical, "dialogue": dialog,
		"form_only": formTests})
}
