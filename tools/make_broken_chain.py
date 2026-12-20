"""Kayıp kuralı testi için bir koşunun kırıntı zincirinden bazı yatay kırıntıları silerek kopuk bir kopya üretir.

Zincirden kırıntı silmek, dönüşte "bir sonraki kırıntının görüntüde olmaması" durumunu yapay olarak oluşturur
(ör. sahne değişti, kırıntı kapandı). Yalnızca ayar rotasının zinciri kullanılır; test rotalarına dokunulmaz.

Kullanım: python3 tools/make_broken_chain.py data/runs/ayar data/runs/ayar_kopuk 14 15 16
          (14 15 16 = silinecek yatay kırıntılar: K14, K15, K16)
"""
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import crumbs as cr  # noqa: E402


def main():
    src, dst = sys.argv[1], sys.argv[2]
    drop_k = {int(v) for v in sys.argv[3:]}
    ch = cr.CrumbChain.load(src)
    drop_idx = {ch.n_vertical - 1 + k for k in drop_k}
    new = cr.CrumbChain()
    new.n_vertical = ch.n_vertical
    for c in ch.crumbs:
        if c.idx in drop_idx:
            continue
        c.idx = len(new.crumbs)
        new.crumbs.append(c)
    os.makedirs(dst, exist_ok=True)
    new.save(dst)
    for f in ("start_EVAL_ONLY.json", "outbound_EVAL_ONLY.csv"):
        shutil.copy(os.path.join(src, f), os.path.join(dst, f))
    import json
    json.dump(sorted(drop_idx), open(os.path.join(dst, "dropped.json"), "w"))
    open(os.path.join(dst, "NOT.txt"), "w", encoding="utf-8").write(
        f"{src} zincirinden silinen yatay kırıntılar: {sorted('K%d' % k for k in drop_k)}\n"
        "Kırıntılar yeniden numaralandı: silinenlerden sonrakiler birer kaydı.\n")
    print(f"{len(ch)} -> {len(new)} kırıntı; silinen: {sorted(drop_k)}; yazıldı: {dst}")


if __name__ == "__main__":
    main()
