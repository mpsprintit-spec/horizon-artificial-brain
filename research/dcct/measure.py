import json,os,resource,subprocess,sys,time
p=sys.argv[1];t=time.perf_counter()
with open(p+'.log','w') as f: rc=subprocess.run(sys.argv[2:],stdout=f,stderr=subprocess.STDOUT).returncode
r=resource.getrusage(resource.RUSAGE_CHILDREN)
json.dump(dict(exit=rc,wall_s=time.perf_counter()-t,cpu_user_s=r.ru_utime,cpu_system_s=r.ru_stime,peak_rss_KiB=r.ru_maxrss),open(p+'.resources.json','w'));sys.exit(rc)
