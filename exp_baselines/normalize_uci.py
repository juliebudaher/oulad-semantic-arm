"""Convert the copy of OULAD distributed by the UCI Machine Learning Repository (DOI 10.24432/C5KK69) to the format of
the copy distributed by the Open University: the UCI copy marks missing values with '?', the Open University copy
leaves them empty. Run it once, from the root of the repository, after placing the CSV files in OULAD/."""
import csv, glob

for path in sorted(glob.glob("./OULAD/*.csv")):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    n = sum(c == "?" for r in rows for c in r)
    if n:
        with open(path, "w", newline="") as f:
            csv.writer(f).writerows([["" if c == "?" else c for c in r] for r in rows])
    print(path, n, "missing values converted")
