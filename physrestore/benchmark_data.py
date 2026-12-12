"""Create identical evaluation images and run the original MATLAB ARPENOS filter."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.io import loadmat, savemat

from .prepare import OUT, CACHE, SIZE, digest, read, save, test_digest
from .train import pool, degrade, SEED


def cases():
    torch.set_num_threads(2)
    if (CACHE/"test.npz").exists():
        manifest = read(OUT/"results/split.json")
        rows = [row for row in manifest["rows"] if row["split"] == "test"]
        with np.load(CACHE/"test.npz") as data:
            x, y = data["inputs"], data["targets"]
        if test_digest(x, y) != manifest["test_sha256"]:
            raise ValueError("Test cache does not match the split. Rebuild using --test-only.")
    else:
        rows, x, y = pool()
    ids = [i for i, row in enumerate(rows) if row["split"] == "test"]
    records = [rows[i].copy() for i in ids]
    clean = [i for i in ids if rows[i]["group"] == "natural"]
    mixed = degrade(y[clean], SEED+2, True)
    for i in clean:
        records.append(dict(group="compound", id="compound_" + rows[i]["id"], family=rows[i]["id"]))
    # Analytic slats supply independent negative controls at two angles and two pitches.
    yy, xx = np.mgrid[:SIZE, :SIZE]
    slats = []
    for pitch in (8, 17):
        for tilt in (0, .16):
            phase = ((yy + tilt*xx) / pitch) % 1
            shade = np.where(phase < .85, .85 - .33 * phase, .28)
            image = np.rint(shade[..., None] * [250, 240, 230]).astype(np.uint8)
            slats.append(image)
            name = f"slats_{pitch}_{tilt}"
            records.append(dict(group="slats", id=name, family=name))
    return records, np.concatenate((x[ids], mixed, slats)), np.concatenate((y[ids], y[clean], slats))


def arpenos(author, matlab):
    from paper_v3.experiments.exp8_arpenos import prepare_author_code
    records, inputs, _ = cases()
    with TemporaryDirectory(prefix="phys-arpenos-") as folder:
        work = Path(folder)
        checksum = prepare_author_code(author, work)
        savemat(work / "inputs.mat", {"frames": inputs.transpose(1, 2, 3, 0)})
        script = """load inputs.mat
out = zeros(size(frames),'single');
for i=1:size(frames,4)
    for channel=1:3
        frame = double(frames(:,:,channel,i));
        if max(frame(:)) == min(frame(:))
            prediction = frame;
        else
            prediction = ARPENOS(frame,64,0);
        end
        assert(all(isfinite(prediction(:))));
        out(:,:,channel,i) = single(min(max(prediction/255,0),1));
    end
    if mod(i,50)==0, fprintf('ARPENOS %d\\n',i); end
end
save('predictions.mat','out','-v6')
"""
        path = work / "compare.m"
        path.write_text(script, encoding="ascii")
        expression = "run('" + path.as_posix().replace("'", "''") + "')"
        subprocess.run([matlab, "-singleCompThread", "-batch", expression], check=True, cwd=OUT)
        predicted = loadmat(work/"predictions.mat")["out"].transpose(3, 0, 1, 2)
        if predicted.shape != inputs.shape or not np.isfinite(predicted).all():
            raise ValueError("Bad ARPENOS output")
        np.save(CACHE/"arpenos.npy", predicted)
        save(CACHE/"arpenos.json", dict(source=checksum, cases=len(records), patch=64,
             inputs_sha256=sha256(inputs.tobytes()).hexdigest(),
             outputs_sha256=digest(CACHE/"arpenos.npy")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", required=True, type=Path)
    parser.add_argument("--matlab", default="matlab")
    args = parser.parse_args()
    arpenos(args.author, args.matlab)
