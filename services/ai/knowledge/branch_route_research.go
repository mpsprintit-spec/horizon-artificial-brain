//go:build horizon_branch_route_training

package knowledge

import "fmt"

// Fit a disposable model using the same bounded solver; no proposal commits here.
func (k *KnowledgeBase) BranchRouteShadowFit(fit []NObservation, probes []CompositionInput) ([]float64, error) {
	k.RLock()
	defer k.RUnlock()
	bank, e := k.compositionBankLocked()
	if e != nil {
		return nil, e
	}
	qs, _ := k.compositionWordsLocked(fit[0].Input.Words)
	if len(qs) != 1 || len(qs[0]) == 0 {
		return nil, fmt.Errorf("unknown anchor reader")
	}
	m := k.loadNModel(bank, qs)
	q := qs[0]
	rows := []NWitness{}
	for _, o := range fit {
		rows = append(rows, NWitness{X: nInput(o.Input), Query: q, Outcome: o.Outcome})
	}
	if !nBoxFitCurriculum(&m, 0, rows) {
		return nil, fmt.Errorf("native scratch fit failed")
	}
	a := make([]float64, len(probes))
	for i, p := range probes {
		a[i] = nPredict(m, nInput(p), q)
	}
	return a, nil
}
