package knowledge

import (
	"bytes"
	"encoding/json"
	"errors"
	"slices"
)

// Run once at restore. The hot read path follows only the referenced groups.
func ValidateContributionState(brain []byte, pending []ContributionGroup) error {
	if len(pending) == 0 && !bytes.Contains(brain, []byte(`"observation_bindings"`)) && !bytes.Contains(brain, []byte(`"conductance"`)) {
		return nil
	}
	var raw struct {
		Edges    []canonicalSynapse `json:"synapses"`
		Patterns []*PatternSynapse  `json:"temporal_patterns"`
	}
	if err := json.Unmarshal(brain, &raw); err != nil {
		return err
	}
	byID := map[PatternID]*PatternSynapse{}
	edges := map[ConductedEdge]*ConductanceHistory{}
	for _, p := range raw.Patterns {
		if p != nil {
			byID[p.ID] = p
		}
	}
	for _, e := range raw.Edges {
		edges[ConductedEdge{Source: e.SourceID, Target: e.TargetID, Kind: e.Kind, Inhibitory: e.Inhibitory}] = e.Dynamic.Conductance
	}
	validateGroup := func(g ContributionGroup, ref *ConductanceRef) error {
		if (len(g.Patterns) == 0) == (len(g.Edges) == 0) || len(g.Edges) > 1024 || len(g.Patterns) > 1024 {
			return errors.New("invalid contribution group size")
		}
		for i, id := range g.Patterns {
			p := byID[id]
			if p == nil || p.Dynamics != OrderedDynamics || (i > 0 && id <= g.Patterns[i-1]) {
				return errors.New("invalid pattern contributor")
			}
			if ref != nil && (p.Conductance == nil || !slices.Contains(p.Conductance.Refs, *ref)) {
				return errors.New("missing reciprocal pattern reference")
			}
		}
		seen := map[ConductedEdge]bool{}
		for _, edge := range g.Edges {
			if edge.Lag < 0 || edge.Lag >= 64 || seen[edge] {
				return errors.New("invalid pulse address")
			}
			seen[edge] = true
			edge.Lag = 0
			h, ok := edges[edge]
			if !ok {
				return errors.New("missing synaptic contributor")
			}
			if ref != nil && (h == nil || !slices.Contains(h.Refs, *ref)) {
				return errors.New("missing reciprocal synaptic reference")
			}
		}
		return nil
	}
	for _, g := range pending {
		if err := validateGroup(g, nil); err != nil {
			return err
		}
	}
	checkRefs := func(h *ConductanceHistory, member func(ContributionGroup) bool) error {
		if h == nil {
			return nil
		}
		seen := map[ConductanceRef]bool{}
		for _, r := range h.Refs {
			p := byID[r.Outcome]
			if p == nil || r.Slot < 0 || r.Slot >= len(p.Bindings) || seen[r] || !member(p.Bindings[r.Slot].Group) {
				return errors.New("invalid contextual conductance reference")
			}
			seen[r] = true
		}
		return nil
	}
	for _, p := range raw.Patterns {
		if p == nil {
			continue
		}
		if err := checkRefs(p.Conductance, func(g ContributionGroup) bool { return slices.Contains(g.Patterns, p.ID) }); err != nil {
			return err
		}
		for i, b := range p.Bindings {
			if b.Version < 0 || b.Version > DownstreamObservationBinding || b.CueDataFrames < 0 || (b.Version == 0 && b.CueDataFrames != 0) || p.Observation == nil || len(p.Observation.Stimulus) < 2 || b.ContextFrames < 0 || b.ContextFrames >= len(p.Observation.Context) || b.FeedbackContextFrames < 0 || b.CueDataFrames > len(p.Observation.Data) || b.FeedbackContextFrames > len(p.Observation.Data)-b.CueDataFrames || b.Observations == 0 || b.Observations > 1<<53 {
				return errors.New("invalid observed trajectory binding")
			}
			if err := validateGroup(b.Group, &ConductanceRef{p.ID, i}); err != nil {
				return err
			}
		}
	}
	for e, h := range edges {
		if err := checkRefs(h, func(g ContributionGroup) bool {
			for _, member := range g.Edges {
				member.Lag = 0
				if member == e {
					return true
				}
			}
			return false
		}); err != nil {
			return err
		}
	}
	return nil
}
