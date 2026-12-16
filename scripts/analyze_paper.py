"""Reproduce study results from saved scores, training records and model predictions."""
from pathlib import Path
import argparse
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path,help='Root of the uncompressed data release')
    parser.add_argument('output',type=Path,help='A new directory outside the data release')
    parser.add_argument('--summaries-only',action='store_true',help='Only the small run-record analyses')
    args=parser.parse_args()
    data=args.data.resolve()
    out=args.output.resolve()
    if not (data/'results/paper_ampc_ef_table.csv').is_file():
        parser.error('Expected the deposit root, with results/ and assays/')
    if out==data or data in out.parents:
        parser.error('Keep analysis output separate from the source data')
    if out.exists():
        parser.error('Use a new output directory')
    out.mkdir(parents=True)
    steps=['analysis']
    if not args.summaries_only:
        steps+=['join','ranks','controls','single']
    for step in steps:
        path=Path(__file__).with_name('paper_'+step+'.py')
        subprocess.run([sys.executable,'-E',str(path),str(data),str(out)],check=True)
    print(f'Analysis results: {out}')


if __name__=='__main__':
    main()
