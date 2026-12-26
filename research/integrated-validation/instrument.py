from pathlib import Path as P
import json
b=P.cwd()
a=b/'r/services/ai/activation/ordered.go'
s=a.read_text()
for pat,label in [('if req.DynamicsEncoding != nil && req.DynamicsEncoding.HasPhysicalMemory()', 'entry'),('trace := req.NeuralTrace.Canonical()', 'memory'),('if observedFeedback {\n\t\te.ApplyActivityPlasticityWithDynamics', 'propagation'),('predictionError := 0.0','activity'),('if verified {','feedback'),('result.PredictionError = predictionError','end')]:
 assert pat in s,pat
 s=s.replace(pat,'if IVHook!=nil { IVHook("'+label+'") }; '+pat,1)
(b/'ordered.go').write_text(s+'\nvar IVHook func(string)\n')
x=b/'r/services/ai/runtime/iv_test.go'
s=x.read_text().replace('import (','import (\n act "github.com/project-horizon/horizon-core/services/ai/activation"')
s+="""
func TestIVLedger(t *testing.T){
 d:=os.Getenv("IV");if d==""{t.Skip()}
 p:=map[string][]k.NodeID{};s1Read(t,d+"/ivpop.json",&p)
 r:=uncaLoad(t,d+"/measured.json")
 events,e:=readEventSegment(d+"/iv.wal",r.LastSequence()+1);s1Check(t,e)
 var rows []any
 var ref []struct{Seq uint64;Case int;Op string}
 s1Read(t,d+"/main.json",&ref);cases:=map[uint64]int{}
 for _,z:=range ref{if z.Op=="feedback"{cases[z.Seq]=z.Case}}
 defer func(){act.IVHook=nil}()
 for i,ev:=range events{
  j,ok:=cases[uint64(ev.Sequence)]
  record:=func(op string){
   key:=fmt.Sprintf("iv%02d",j)
   sum:=func(a,b string)float64{w:=0.;for _,x:=range p[key+a]{for _,y:=range p[key+b]{if s:=r.brain.Registry.GetByID(x).FindDynamicSynapse(y,false);s!=nil{w+=s.Weight}}};return w}
   w:=0.;for _,pat:=range r.brain.Patterns.All(){if pat.Observation!=nil{f:=pat.Observation.Stimulus;if len(f)==2&&slices.Equal(f[0],p[key+"X"])&&slices.Equal(f[1],p[key+"T"]){w+=pat.Weight}}}
   rows=append(rows,[]any{ev.Sequence,op,sum("X","T"),sum("X","B"),sum("H","T"),sum("Z","Q"),w})
  }
  if ok{record("start");act.IVHook=record}
  s1Check(t,replayEventLogFromSequence(r,events[i:i+1],ev.Sequence))
  act.IVHook=nil
  if ok{record("finish")}
 }
 if u2Snapshot(t,r)!=u2Snapshot(t,uncaLoad(t,d+"/later.json")){t.Fatal("digest")}
 s1Write(t,d+"/ledger.json",rows)
}
"""
(b/'audit.go').write_text(s)
(b/'overlay.json').write_text(json.dumps({'Replace':{str(a):str(b/'ordered.go'),str(x):str(b/'audit.go')}}))
