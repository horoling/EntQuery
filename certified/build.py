#!/usr/bin/env python3
"""Build the unchanged latest SMC policies and the sampling fallback (macOS)."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
POLICIES={'priority':0,'hard':1,'dynamic':2}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--policy',choices=[*POLICIES,'all'],default='dynamic')
    args=ap.parse_args()
    if sys.platform!='darwin':raise SystemExit('The existing SMC backend requires Apple Accelerate; geometry-only Python tests are portable.')
    out=ROOT/'build';out.mkdir(exist_ok=True);source=ROOT/'native'
    compiler=os.environ.get('CXX','c++')
    flags=[compiler,'-O2','-std=c++17','-ffp-contract=off','-Wno-deprecated-declarations','-I'+str(source)]
    for policy,mode in POLICIES.items():
        if args.policy not in (policy,'all'):continue
        subprocess.run(flags+['-DCREDIT_MODE='+str(mode),'-DSCORE_ENTROPY_WEIGHT=1.0',
            str(source/'entquery_smc_backend.cpp'),str(source/'rng_np.cpp'),'-framework','Accelerate',
            '-o',str(out/('smc_'+policy))],check=True)
    subprocess.run(flags+[str(source/'entquery_rejection_auditor.cpp'),'-o',str(out/'rejection_auditor')],check=True)
    print('Built',args.policy,'and sampling fallback in',out)


if __name__=='__main__':main()
