"""
LANGKAH 08 — Rekap uji pengulangan seed pelatihan (opsional).

Membaca hasil seed utama (hasil/) dan seed tambahan (hasil/seed_*/), lalu menyusun:
  hasil/rekap_seed_per_seed.csv : per seed — epoch terbaik, ROUGE-L validasi, rerata S2 tiap metrik,
                                  selisih S2 − S1, dan U> (S2 > S1)
  hasil/rekap_seed.csv          : rerata ± simpangan baku antar-seed untuk setiap kolom di atas,
                                  serta jumlah seed dengan S2 > S1 (selisih rerata positif)
  hasil/rekap_seed.md           : versi tabel siap salin ke Bab IV
Seed hanya memengaruhi S2; S0 dan S1 identik di semua seed, dan pembagian data tetap (SEED_SPLIT).

Jalankan setelah langkah 04–06 dijalankan untuk setiap seed:
  python langkah_08_rekap_seed.py
"""
from __future__ import annotations

import json

import pandas as pd

import config as C

METRIK = ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore"]


def satu_seed(seed: int) -> dict | None:
    _, OUT = C.dir_seed(seed)
    f_ring, f_u = OUT / "tabel_ringkasan_skor.csv", OUT / "tabel_persentase_dokumen.csv"
    if not f_ring.exists() or not f_u.exists():
        return None
    ring = pd.read_csv(f_ring)
    u = pd.read_csv(f_u)
    h = {"seed": seed}
    lat = OUT / "ringkasan_pelatihan.json"
    if lat.exists():
        d = json.loads(lat.read_text(encoding="utf-8"))
        h["epoch_terbaik"] = d.get("epoch_terbaik")
        h["rougeL_validasi_terbaik"] = round(d.get("rougeL_validasi_terbaik", float("nan")), 2)
    for m in METRIK:
        h[f"S2_{m}"] = float(ring[(ring.skenario == "S2") & (ring.metrik == m)]["rerata"].iloc[0])
        b = u[(u.perbandingan == "S2 vs S1") & (u.metrik == m)].iloc[0]
        h[f"selisih_S2-S1_{m}"] = float(b["selisih_rerata"])
        h[f"U>_S2vsS1_{m}"] = float(b["U>"])
    return h


def main():
    seeds = [C.SEED_LATIH] + [s for s in C.SEED_ULANG if s != C.SEED_LATIH]
    rows = [r for r in (satu_seed(s) for s in seeds) if r]
    belum = [s for s in seeds if s not in {r["seed"] for r in rows}]
    if belum:
        print(f"[!] Seed belum lengkap (jalankan langkah 04–06 dengan --seed): {belum}")
    if not rows:
        return
    per = pd.DataFrame(rows)
    per.round(2).to_csv(C.OUT_DIR / "rekap_seed_per_seed.csv", index=False)

    kol = [c for c in per.columns if c != "seed"]
    rekap = pd.DataFrame({"kolom": kol,
                          "rerata": [per[c].mean() for c in kol],
                          "simpangan_baku": [per[c].std(ddof=1) if len(per) > 1 else float("nan") for c in kol],
                          "min": [per[c].min() for c in kol], "maks": [per[c].max() for c in kol]}).round(2)
    rekap.to_csv(C.OUT_DIR / "rekap_seed.csv", index=False)

    unggul = {m: int((per[f"selisih_S2-S1_{m}"] > 0).sum()) for m in METRIK}
    md = [f"# Rekap uji pengulangan seed (n = {len(per)} seed: {', '.join(map(str, per.seed))})\n",
          "## Per seed\n", per.round(2).to_markdown(index=False),
          "\n## Rerata ± simpangan baku antar-seed\n", rekap.to_markdown(index=False),
          "\n## Konsistensi arah\n"]
    md += [f"- {m}: S2 > S1 pada {k} dari {len(per)} seed" for m, k in unggul.items()]
    (C.OUT_DIR / "rekap_seed.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
