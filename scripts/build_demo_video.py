"""Compose a 58-second course demo from verified saved replays (no training)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONT = '/System/Library/Fonts/Supplemental/Arial.ttf'
BOLD = '/System/Library/Fonts/Supplemental/Arial Bold.ttf'
BG, FG, MUTED = '#101b2c', '#f4f6fa', '#b8c8dc'
COLORS = ['#62d6e8', '#ffbe72']
FPS, DURATION = 24, 58


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ffmpeg', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    sources = [ROOT / 'videos/doorkey_demo_frames_20261109',
               ROOT / 'videos/doorkey_demo_frames_20261115_map20008']
    manifests = [json.loads((p / 'manifest.json').read_text()) for p in sources]
    metrics = ROOT / 'results/analysis/course_delivery_20261104_evidence_v2/per_seed_metrics.csv'
    intervals = ROOT / 'results/analysis/paired_extension_20261101/comparison_cumulative10/paired_bootstrap_intervals.csv'
    rows = list(csv.DictReader(metrics.open()))
    ci = list(csv.DictReader(intervals.open()))
    values = {}
    for split in ['6x6', '8x8']:
        values[split] = []
        for method in ['baseline', 'improved']:
            selected = [r for r in rows if r['experiment'] == method and r['split'] == split]
            assert len(selected) == 10
            values[split].append(sum(float(r['success_rate']) for r in selected) * 10)
    for manifest in manifests:
        a, b = manifest['episodes']
        assert a['initial_grid'] == b['initial_grid'] and a['initial_state'] == b['initial_state']
        for case in [a, b]:
            assert hashlib.sha256((ROOT / case['checkpoint']).read_bytes()).hexdigest() == case['checkpoint_sha256']
            records = json.loads((ROOT / case['trajectory_source']).read_text())
            original = next(r for r in records if r['episode_seed'] == case['episode_seed'])
            for key in original:
                if key == 'episode':  # Position in evaluation batch, not environment seed.
                    continue
                assert original[key] == case[key], key
    def txt(draw, xy, text, size=26, color=FG, bold=False):
        font = ImageFont.truetype(BOLD if bold else FONT, size)
        assert draw.textbbox(xy, text, font=font)[2] <= 1260, text
        draw.text(xy, text, font=font, fill=color)
    def base(t, section):
        im = Image.new('RGB', (1280, 720), BG)
        d = ImageDraw.Draw(im)
        txt(d, (40, 23), 'AIAA 4220   /   MINIGRID DOORKEY', 20, MUTED, True)
        txt(d, (1000, 23), section, 20, MUTED)
        d.rectangle((40, 697, 1240, 701), fill='#293b51')
        d.rectangle((40, 697, 40 + int(1200*t/DURATION), 701), fill=COLORS[0])
        return im, d
    cache = {}
    def frame(t):
        if t < 7:
            im, d = base(t, '01 / QUESTION')
            txt(d, (40, 110), 'Can four frames help an agent remember?', 46, bold=True)
            txt(d, (40, 185), 'PPO baseline K=1  vs  four-frame PPO K=4', 34, COLORS[0])
            for y, title, body in [(280, 'TASK', 'Pick up the key, unlock the door, reach the green goal.'),
                                   (370, 'CONTROL', 'Train on 6x6: 1 million steps per seed, same PPO settings.'),
                                   (460, 'DEMO', 'Two paired 8x8 zero-shot test maps. Final checkpoints, seed 0.')]:
                txt(d, (40, y), title, 20, MUTED, True)
                txt(d, (40, y+33), body, 29)
            txt(d, (40, 600), 'Policy input: partial 7x7 view. Full maps below are for viewers only.', 26, MUTED)
            txt(d, (40, 643), 'Hypothesis: recent visual history may improve success under partial observation.', 25)
        elif t < 41:
            pair = 0 if t < 24 else 1
            local = t - (7 if pair == 0 else 24)
            manifest = manifests[pair]
            im, d = base(t, f'0{pair+2} / REPLAY')
            txt(d, (40, 65), f"Same map, opposite outcomes  /  test seed {manifest['episodes'][0]['episode_seed']}", 34, bold=True)
            txt(d, (40, 110), '8x8 zero-shot transfer  |  training seed 0  |  deterministic final policies', 23, MUTED)
            for j, case in enumerate(manifest['episodes']):
                x = 40 + j*620
                # Accelerated failures subsample displayed states after the first eight actions.
                if case['success']:
                    step = min(case['steps'], int(local*1.4))
                    speed = '1.4 actions/s'
                else:
                    step = min(case['steps'], int(local*2) if local < 4 else 8+int((local-4)*58))
                    speed = '2 actions/s' if local < 4 else '58 actions/s (accelerated)'
                txt(d, (x, 150), f"K={case['frame_stack']} PPO", 27, COLORS[j], True)
                txt(d, (x+175, 155), f"Step {step:03d} / {case['steps']}", 23)
                path = sources[pair] / case['experiment'] / f'frame_{step:04d}.png'
                if str(path) not in cache:
                    cache[str(path)] = Image.open(path).convert('RGB').resize((430, 430), Image.Resampling.NEAREST)
                im.paste(cache[str(path)], (x+65, 190))
                events = {e for entry in case['trajectory'][:step] for e in entry['events']}
                state = 'Searching / no key acquired'
                if 'picked_key' in events: state = 'Key acquired'
                if 'opened_door' in events: state = 'Door unlocked and opened'
                if step == case['steps']: state = 'SUCCESS: goal reached' if case['success'] else 'FAILURE: timeout, no key acquired'
                txt(d, (x, 630), state, 24, COLORS[j], True)
                txt(d, (x, 664), speed, 20, MUTED)
        elif t < 52:
            im, d = base(t, '04 / RESULTS')
            txt(d, (40, 83), 'Individual replays do not establish an advantage', 42, bold=True)
            txt(d, (40, 150), 'Final success: 10 training seeds; 100 test episodes / seed / size', 29, MUTED)
            txt(d, (40, 228), 'TEST', 24, MUTED)
            txt(d, (325, 228), 'K=1', 24, COLORS[0], True)
            txt(d, (520, 228), 'K=4', 24, COLORS[1], True)
            txt(d, (730, 228), 'PAIRED DIFFERENCE [95% CI]', 24, MUTED)
            for y, split in [(290, '6x6'), (390, '8x8')]:
                a, b = values[split]
                r = next(r for r in ci if r['split']==split and r['metric']=='success_rate')
                txt(d, (40, y), split, 42, bold=True)
                txt(d, (325, y), f'{a:.1f}%', 42, COLORS[0])
                txt(d, (520, y), f'{b:.1f}%', 42, COLORS[1])
                text = f"{100*float(r['mean_delta']):+.1f} pp [{100*float(r['bootstrap_95_low']):+.1f}, {100*float(r['bootstrap_95_high']):+.1f}]"
                txt(d, (730, y+6), text, 30)
            txt(d, (40, 505), 'Seed-paired bootstrap intervals cross zero; no clear improvement.', 29, bold=True)
            txt(d, (40, 570), '10-seed archived summaries; raw records for added seeds 3-9 unavailable locally.', 25, MUTED)
            txt(d, (40, 612), 'Replays: locally verified seed-0 checkpoints. Cases are illustrative, not a random sample.', 24, MUTED)
            txt(d, (40, 652), 'CI resamples training-seed pairs; pp = percentage points.', 23, MUTED)
        else:
            im, d = base(t, '05 / TAKEAWAY')
            txt(d, (40, 105), 'What the behavior shows', 48, bold=True)
            txt(d, (40, 215), 'SUCCESS', 24, COLORS[0], True)
            txt(d, (40, 258), 'Key pickup > door opening > goal: the task chain is learned.', 32)
            txt(d, (40, 340), 'FAILURE', 24, COLORS[1], True)
            txt(d, (40, 383), 'Both shown failures time out without acquiring the key.', 32)
            txt(d, (40, 475), 'These replays do not identify why the policies fail.', 28, MUTED)
            txt(d, (40, 532), 'Four-frame history does not show a reliable transfer benefit here.', 32, bold=True)
            txt(d, (40, 623), 'Saved evaluation replays  |  No retraining  |  AI-assisted video editing', 24, MUTED)
        return im
    video = out / 'MiniGrid_DoorKey_Demo.mp4'
    proc = subprocess.Popen([args.ffmpeg, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', '1280x720', '-r', str(FPS), '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'fast',
        '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(video)], stdin=subprocess.PIPE)
    for i in range(FPS*DURATION):
        im = frame(i/FPS)
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    times = [3, 10, 20, 27, 38, 46, 55]
    for t in times:
        frame(t).save(out / f'preview_{t:02d}s.png')
    # Compact two-column contact sheet.
    contact = Image.new('RGB', (1280, 1440), BG)
    for index,t in enumerate(times):
        contact.paste(frame(t).resize((640,360)), ((index%2)*640,(index//2)*360))
    contact.save(out/'contact_sheet.png')
    inputs = [metrics, intervals] + [p/'manifest.json' for p in sources]
    inputs += [ROOT/c['trajectory_source'] for m in manifests for c in m['episodes']]
    info = {'duration_seconds': DURATION, 'fps': FPS, 'resolution': [1280,720],
            'audio': 'none; English on-screen captions', 'inputs_sha256':
            {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
            'video_sha256':hashlib.sha256(video.read_bytes()).hexdigest(),
            'case_selection': 'Two seed-0 maps with opposite outcomes; illustrative, not random.',
            'playback': 'Success 1.4 actions/s; failures first 8 at 2/s, remainder 58/s; display subsamples accelerated actions.',
            'verification': 'Final checkpoint hashes and original trajectories match manifests; both map pairs replayed from policies this session.'}
    (out/'manifest.json').write_text(json.dumps(info, indent=2)+'\n')
    print(video.resolve())

if __name__ == '__main__':
    main()
