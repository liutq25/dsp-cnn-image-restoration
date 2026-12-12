"""Replay the two extremes of the archived Exp9 mixed-print comparison."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat, savemat
import torch

from paper_v3.experiments import exp8_arpenos
from paper_v3.experiments.exp9_confirmation import data, old
from paper_v3.src.structured_rank2 import estimate_structured_rank2


def ranked_scenes():
    primary = old.load_json(data.OUT / "confirmation.json")
    external = old.load_json(data.OUT / "external.json")
    secondary_lock = old.load_json(data.OUT / "external_protocol.json")
    if (primary["protocol_sha256"] != old.digest(data.OUT / "protocol.json")
            or secondary_lock["primary_sha256"] != old.digest(data.OUT / "confirmation.json")
            or external["protocol_sha256"] != old.digest(data.OUT / "external_protocol.json")):
        raise ValueError("The score archives do not refer to the same confirmation.")
    rows = primary["groups"]["mixed"]["rows"]
    others = external["groups"]["mixed"]["rows"]
    ranked = []
    for row, other in zip(rows, others, strict=True):
        if row["scene"] != other["scene"] or row["scores"]["structured"] != other["scores"]["structured"]:
            raise ValueError("Unpaired scene or model output")
        scores = {**row["scores"], "arpenos": other["scores"]["arpenos"]}
        gap = scores["structured"]["full"] - max(scores[k]["full"] for k in ("arpenos", "wavelet"))
        ranked.append((gap, row["scene"], scores))
    return sorted(ranked, key=lambda item: (item[0], item[1]))


def replay_cases(spec, scene):
    index, source = next((i, s) for i, s in enumerate(spec["sources"]) if s["path"] == scene)
    source_path = data.DATA / scene
    if old.digest(source_path) != source["sha256"]:
        raise ValueError(f"Changed source: {scene}")
    clean = old.exp.center_crop_256(source_path, 256)
    cases = {}
    for group, target, observed, mask, _ in data.cases(clean, spec["draw_index_offset"] + index):
        if group in ("embedded_texture", "mixed"):
            cases[group] = (target, observed, mask)
        if len(cases) == 2:
            break
    np.testing.assert_array_equal(cases["embedded_texture"][0], cases["mixed"][0])
    return cases


def arpenos_frames(author, matlab, observations):
    with TemporaryDirectory(prefix="exp9-showcase-") as folder:
        work = Path(folder)
        checksum = exp8_arpenos.prepare_author_code(author, work)
        if checksum != old.load_json(old.OUT / "arpenos.json")["batch_source_sha256"]:
            raise ValueError("ARPENOS batch source differs from the archived comparison")
        for i, frame in enumerate(observations):
            savemat(work / f"in_{i}.mat", {"image": np.rint(frame * 255).astype(np.uint8)})
        script = """files = dir('in_*.mat');
for i = 1:numel(files)
    input = load(files(i).name);
    output = zeros(size(input.image), 'single');
    for c = 1:3
        v = ARPENOS(double(input.image(:,:,c)), 128, 0);
        output(:,:,c) = single(min(max(v ./ 255, 0), 1));
    end
    save(['out_' files(i).name], 'output', '-v6');
end
"""
        (work / "replay.m").write_text(script, encoding="ascii")
        script_path = (work / "replay.m").as_posix().replace("'", "''")
        subprocess.run([matlab, "-singleCompThread", "-batch", f"run('{script_path}')"],
                       cwd=data.OUT, check=True)
        return [loadmat(work / f"out_in_{i}.mat")["output"] for i in range(len(observations))]


def show_panel(ax, frame, title, caption):
    ax.imshow(np.clip(frame, 0, 1), interpolation="nearest")
    ax.set_title(title, fontsize=12)
    ax.set_xlabel(caption, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def build(args):
    spec = old.load_json(data.OUT / "protocol.json")
    ranked = ranked_scenes()
    chosen = [ranked[-1], ranked[0]]
    cases = [replay_cases(spec, scene) for _, scene, _ in chosen]
    classical = arpenos_frames(args.author, args.matlab, [c["mixed"][1] for c in cases])
    render_pairs(args.out, spec, chosen, cases, classical)
    gaps = [entry[0] for entry in ranked]
    print(f"{len(gaps)} paired scenes; wins {sum(x > 0 for x in gaps)}; mean {np.mean(gaps):+.3f} dB")


def render_pairs(out, spec, chosen, cases, classical):
    ratio, strength = map(float, spec["wavelet"].split("/"))
    model = old.load_cnn()
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 5, figsize=(13.2, 6.5), layout="constrained")
    mech, panels = plt.subplots(2, 3, figsize=(8.6, 6.5), layout="constrained")
    fig.suptitle("同一张输入，两种传统滤波与项目方法共用相同的 CourseCNN", fontsize=17)
    mech.suptitle("保留中央印花，开关额外干扰", fontsize=17)
    for row, ((gap, scene, archive), pair, arpenos) in enumerate(zip(chosen, cases, classical, strict=True)):
        target, obs, mask = pair["mixed"]
        filtered, peaks, decision = estimate_structured_rank2(obs, device=device)
        wavelet = old.wavelet_fft_destripe(obs, ratio_thresh=ratio)
        frames = (obs + strength * (wavelet - obs), arpenos, filtered)
        show_panel(axes[row, 0], obs, "仿真输入", f"BSDS {Path(scene).stem}")
        for col, (name, label, frame) in enumerate(zip(
                ("wavelet", "arpenos", "structured"), ("小波 + FFT", "ARPENOS", "本项目"),
                frames, strict=True), start=1):
            output = old.exp.infer(model, old.exp.tensor_features(old.exp.input_array(frame)))
            scores = old.score(output, target, mask)
            for region, val in scores.items():
                np.testing.assert_allclose(val, archive[name][region], atol=0.005, rtol=0)
            show_panel(axes[row, col], output, label, f"{scores['full']:.2f} dB")
        show_panel(axes[row, 4], target, "应保留的参考图", f"相对较强对照 {gap:+.2f} dB")
        if row == 0:
            _, only, _ = pair["embedded_texture"]
            kept, no_peaks, _ = estimate_structured_rank2(only, device=device)
            np.testing.assert_array_equal(kept, only)
            if no_peaks or len(peaks) != 1:
                raise ValueError("Replay no longer reproduces the zero/one component decisions")
            for r, (image, front, label, caption) in enumerate((
                    (only, kept, "仅保留印花", "扣除 0 个分量"),
                    (obs, filtered, "同一印花加上干扰", "扣除 1 个分量"))):
                show_panel(panels[r, 0], image, "仿真输入", label)
                show_panel(panels[r, 1], 0.5 + 2 * (image - front), "被扣除的信号", "中灰为零，差值放大 2 倍")
                show_panel(panels[r, 2], front, "周期滤波输出", caption)
            print(scene, decision, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    for figure, name in ((fig, "mixed_extremes"), (mech, "print_pair")):
        figure.savefig(out / f"{name}.png", dpi=160)
        plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", required=True, type=Path, help="Directory with original ARPENOS 1.2 MATLAB files")
    parser.add_argument("--matlab", default="matlab")
    parser.add_argument("--out", type=Path, default=data.OUT)
    build(parser.parse_args())
