package knowledge

import "strconv"

// PrefixTransitions is configured only in a serialized experimental process.
var PrefixTransitions bool

type cpsPrefix struct {
	parent, depth int
	frame         []NodeID
	children      map[string]int
}

func cpsPopulationKey(frame []NodeID) string {
	key := ""
	for _, id := range frame {
		key += strconv.FormatInt(int64(id), 10) + ","
	}
	return key
}
func (rows CPSCache) transitionQualities(data [][]NodeID) []float64 {
	nodes := []cpsPrefix{{parent: -1, children: map[string]int{}}}
	leaves := make([]int, len(rows))
	for i := range leaves {
		leaves[i] = -1
	}
	for i, row := range rows {
		if row.Base <= 0 {
			continue
		}
		parent := 0
		for _, frame := range row.Expected {
			key := cpsPopulationKey(frame)
			child, ok := nodes[parent].children[key]
			if !ok {
				child = len(nodes)
				nodes = append(nodes, cpsPrefix{parent: parent, depth: nodes[parent].depth + 1, frame: frame, children: map[string]int{}})
				nodes[parent].children[key] = child
			}
			parent = child
		}
		leaves[i] = parent
	}
	active := make([]bool, len(nodes))
	active[0] = true
	for _, frame := range data[max(0, len(data)-ContextMaxFrames):] {
		hits := make([]bool, len(nodes))
		parents := make([]bool, len(nodes))
		for i := 1; i < len(nodes); i++ {
			v := nodes[i]
			if active[v.parent] && populationMatches(v.frame, frame) {
				hits[i] = true
				parents[v.parent] = true
			}
		}
		// Parent indices precede child indices. This is a topological pass.
		clearing := make([]bool, len(nodes))
		for i := 1; i < len(nodes); i++ {
			// Root is the empty prefix. Distinct first populations start
			// independent learned sequences, while a repeated first population resets itself.
			clearing[i] = (hits[i] && nodes[i].parent == 0) || (nodes[i].parent > 0 && parents[nodes[i].parent]) || clearing[nodes[i].parent]
			if clearing[i] {
				active[i] = false
			}
		}
		for i := 1; i < len(nodes); i++ {
			if hits[i] && active[nodes[i].parent] {
				active[i] = true
			}
		}
	}
	q := make([]float64, len(rows))
	for i, leaf := range leaves {
		if leaf >= 0 && active[leaf] {
			q[i] = 1
		}
	}
	return q
}
