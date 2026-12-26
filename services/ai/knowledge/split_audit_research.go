//go:build horizon_split_audit_research

package knowledge

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
)

type SplitResearchInventory struct {
	Features, Heads int
	SharedPrefixSHA string
	QueryKnown      bool
	TailNonzero     int
	Query           []NodeID
}

func (k *KnowledgeBase) SplitResearchAudit(words [][]float64, prefix int) (SplitResearchInventory, error) {
	k.RLock()
	defer k.RUnlock()
	bank, e := k.compositionBankLocked()
	if e != nil {
		return SplitResearchInventory{}, e
	}
	qs, _ := k.compositionWordsLocked(words)
	if len(qs) != 1 {
		return SplitResearchInventory{}, fmt.Errorf("one query required")
	}
	m := k.loadNModel(bank, qs)
	if prefix < 0 || prefix > len(m.Circuits) {
		return SplitResearchInventory{}, fmt.Errorf("invalid audited shared prefix")
	}
	b, e := json.Marshal(m.Circuits[:prefix])
	if e != nil {
		return SplitResearchInventory{}, e
	}
	tail := 0
	for _, w := range m.Heads[0].W[prefix:] {
		if w != 0 {
			tail++
		}
	}
	return SplitResearchInventory{Features: len(m.Circuits), Heads: len(k.BrainState.NResolution.Heads), SharedPrefixSHA: fmt.Sprintf("%x", sha256.Sum256(b)), QueryKnown: m.Heads[0].Known, Query: qs[0], TailNonzero: tail}, nil
}
