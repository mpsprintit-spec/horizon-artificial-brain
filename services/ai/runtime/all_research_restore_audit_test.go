//go:build horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training
package runtime
import("os"; "path/filepath";"testing")
func TestRestoreAllResearchForAudit(t *testing.T){
 s:=longSetup(t)
 cp:=reuseCheckpoint(t,s,81951)
 r:=l1Load(t,cp)
 if r.LastSequence()!=81951{t.Fatal(r.LastSequence())}
 z,e:=os.ReadFile(cp);s1Check(t,e)
 t.Logf("retrieved complete frozen research Brain: %d, SHA256 %s",r.LastSequence(),s1Digest(z))
 f:=sfNativeIDs(t,r,s1Pop(t,os.Getenv("HORIZON_HISTORIC_S1")),s)
 s1Write(t,filepath.Join(s.Root,"out","object-contract.json"),map[string]any{"S1_readout_groups":f.S1,"S2_readout_group":f.S2,"historical_input_populations":f.Pop})
}
