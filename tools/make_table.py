import csv, glob, os

print("| Run | Algorithm | Variant | Time (ms) | Speedup vs CPU | Check |")
print("| --- | --- | --- | ---: | ---: | --- |")
for f in sorted(glob.glob("results/*.csv")):
    run = os.path.basename(f)[:-4]
    with open(f) as fh:
        for r in csv.DictReader(fh):
            print(f"| {run} | {r['algo']} | {r['variant']} | {r['median_ms']} | {r['speedup_vs_cpu']}x | {r['check']} |")