"""Use the protected JARVIS audit fixtures after training."""
from pathlib import Path
import sys
from acquire_sparks import acquire

work=Path(sys.argv[1])
audit=work/"audit"
for r in (0,1):
    root,models=audit/f"r{r}",work/f"round{r}"
    print("Round",r)
    for name in ['11','12','14','parent','dup','old','ok']:
        try:
            table=acquire(root,models,audit/f'pool{r+1}-{name}.xyz')
        except ValueError as exc:
            if name=='ok' or not any(s in str(exc) for s in ['crosses partitions','duplicate','already in']):
                raise
            print('PASS reject',name,exc)
        else:
            assert name=='ok' and len(table)==1
            print('PASS accepted',table.to_string(index=False))
