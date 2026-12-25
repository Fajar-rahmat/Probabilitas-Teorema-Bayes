# Tugas 3: Verifikasi Teorema Bayes, Confusion Matrix, dan Naive Bayes

def evaluasi_skrining(total, prior, sensitivitas, fpr):
    sakit = round(total * prior)
    sehat = total - sakit
    tp = round(sakit * sensitivitas)
    fn = sakit - tp
    fp = round(sehat * fpr)
    tn = sehat - fp

    p_positif = sensitivitas * prior + fpr * (1 - prior)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return {
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "P(+)": p_positif,
        "P(S|+)": sensitivitas * prior / p_positif,
        "Accuracy": (tp + tn) / total,
        "Precision": precision,
        "Recall": recall,
        "Specificity": tn / (tn + fp),
        "NPV": tn / (tn + fn),
        "F1-Score": 2 * precision * recall / (precision + recall),
    }

def naive_bayes(gejala, prior, likelihood):
    skor = {}
    for kelas in prior:
        nilai = prior[kelas]
        for nama, ada in gejala.items():
            p_ya = likelihood[kelas][nama]
            nilai *= p_ya if ada else 1 - p_ya
        skor[kelas] = nilai
    evidence = sum(skor.values())
    posterior = {k: v / evidence for k, v in skor.items()}
    return skor, evidence, posterior

print("=" * 45)
print("KASUS 1: SKRINING TBC (2.000 pasien)")
print("=" * 45)
for nama, prior in [("Klinik Umum", 0.05), ("Daerah Endemis", 0.25)]:
    h = evaluasi_skrining(2000, prior, 0.90, 0.10)
    print(f"\n{nama} (Prior = {prior:.0%})")
    print(f"  TP={h['TP']}  FN={h['FN']}  FP={h['FP']}  TN={h['TN']}")
    for kunci in list(h)[4:]:
        print(f"  {kunci:<12}: {h[kunci]:.2%}")

total = 200
jumlah = {"Tifus": 60, "Infeksi Virus": 140}
data = {
    "Tifus": {"demam": 48, "lidah": 42, "mual": 36},
    "Infeksi Virus": {"demam": 28, "lidah": 14, "mual": 70},
}
prior = {k: n / total for k, n in jumlah.items()}
likelihood = {k: {g: x / jumlah[k] for g, x in d.items()} for k, d in data.items()}
pasien = {
    "Pasien A": {"demam": True, "lidah": False, "mual": True},
    "Pasien B": {"demam": True, "lidah": True, "mual": False},
}

print("\n" + "=" * 45)
print("KASUS 2: NAIVE BAYES")
print("=" * 45)
for nama, gejala in pasien.items():
    skor, evidence, posterior = naive_bayes(gejala, prior, likelihood)
    print(f"\n{nama}")
    for k in skor:
        print(f"  Skor {k:<14}: {skor[k]:.4f}")
    print(f"  Evidence P(X)      : {evidence:.4f}")
    for k in posterior:
        print(f"  P({k} | X): {posterior[k]:.2%}")
    print(f"  Kesimpulan diagnosis: {max(posterior, key=posterior.get)}")