"""Drive the running Streamlit app with a real browser and capture screenshots.

Assumes the app is already serving on http://127.0.0.1:8502 (see the bash call
that launches it). Every step prints PASS/FAIL so a partial run is still usable
evidence, and the screenshots land in reports/app_screenshots/.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / 'reports' / 'app_screenshots'
SHOTS.mkdir(parents=True, exist_ok=True)
URL = 'http://127.0.0.1:8502'
JS_METRICS = """() => {
  const out = {};
  document.querySelectorAll('[data-testid="stMetric"]').forEach(m => {
    const l = m.querySelector('[data-testid="stMetricLabel"]');
    const v = m.querySelector('[data-testid="stMetricValue"]');
    if (l && v) out[l.innerText.trim()] = v.innerText.trim();
  });
  return out;
}"""

steps: list[tuple[str, bool, str]] = []


def step(name, fn):
    try:
        detail = fn()
        steps.append((name, True, str(detail)))
        print(f'PASS {name}: {detail}', flush=True)
    except Exception as exc:  # noqa: BLE001
        steps.append((name, False, f'{type(exc).__name__}: {exc}'))
        print(f'FAIL {name}: {type(exc).__name__}: {exc}', flush=True)


def main() -> int:
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path='/usr/bin/google-chrome',
            args=['--no-sandbox', '--disable-dev-shm-usage'])
        page = browser.new_context(viewport={'width': 1440, 'height': 950},
                                   device_scale_factor=2).new_page()
        page.goto(URL, wait_until='load', timeout=60000)
        page.wait_for_selector('text=End-to-End Bank Marketing', timeout=60000)
        page.wait_for_timeout(5000)

        def scroll_main(dy):
            page.locator('[data-testid="stMain"]').first.evaluate('(el, dy) => { el.scrollTop += dy; }', dy)

        def shot(name, full=False):
            page.screenshot(path=str(SHOTS / name), full_page=full)
            return f'{name} ({(SHOTS / name).stat().st_size // 1024} KB)'

        def tab(label):
            page.get_by_role('tab', name=label).click()
            page.wait_for_timeout(1800)

        step('app loads in a browser', lambda: shot('01_overview.png'))

        def overview_charts():
            page.get_by_text('Q1 · Term-deposit outcome').scroll_into_view_if_needed()
            page.wait_for_timeout(2000)
            return shot('02_overview_charts.png')

        step('EDA charts render', overview_charts)

        def single():
            tab('Single prediction')
            page.wait_for_timeout(800)
            page.get_by_role('spinbutton', name='Age').fill('67')
            page.get_by_role('spinbutton', name='Balance (EUR)').fill('2400')
            page.get_by_role('button', name='Predict').click()
            page.wait_for_timeout(3000)
            scroll_main(430)
            page.wait_for_timeout(1200)
            return shot('03_single_prediction.png')

        step('single-record prediction', single)

        def upload(path, expect_text, name):
            tab('Batch prediction (CSV)')
            page.set_input_files('input[type="file"]', str(path))
            page.wait_for_selector(f'text={expect_text}', timeout=45000)
            page.wait_for_timeout(2500)
            return shot(name)

        step('batch: clean comma CSV',
             lambda: upload(ROOT / 'sample_data' / 'sample_clean.csv', 'Read 20 rows', '04_batch_clean.png'))

        def download():
            with page.expect_download(timeout=30000) as dl:
                page.get_by_role('button', name='Export predictions (CSV)').click()
            path = '/tmp/downloaded_predictions.csv'
            dl.value.save_as(path)
            lines = sum(1 for _ in open(path))
            return f'downloaded {path}, {lines - 1} data rows'

        step('batch: export predictions download', download)

        step('batch: messy CSV (blank cells, shuffled columns)',
             lambda: upload(ROOT / 'sample_data' / 'sample_messy.csv', 'Read 20 rows', '05_batch_messy.png'))

        step('batch: missing required column',
             lambda: upload('/tmp/missing_column.csv', 'missing required columns', '06_batch_missing_column.png'))

        step('batch: semicolon CSV',
             lambda: upload('/tmp/semicolon_clean.csv', 'Read 20 rows', '07_batch_semicolon.png'))

        def threshold():
            tab('Models & bonus challenges')
            page.wait_for_timeout(1500)
            page.get_by_text('Bonus 3 · Dynamic decision threshold').scroll_into_view_if_needed()
            page.wait_for_timeout(1200)
            return shot('08_bonus_threshold.png')

        step('bonus 3 threshold panel', threshold)

        def slider():
            """Drag the threshold and prove the *labelled* metrics change."""
            rng = page.locator('input[type="range"]').first
            before = page.evaluate(JS_METRICS)
            value_before = rng.input_value()
            box = page.locator('[role="group"][aria-label="Decision threshold"]').first.bounding_box()
            y = box['y'] + box['height'] / 2
            page.mouse.move(box['x'] + box['width'] * 0.5, y)
            page.mouse.down()
            page.mouse.move(box['x'] + box['width'] * 0.30, y, steps=15)
            page.mouse.up()
            # the widget rerun is asynchronous: poll until Recall actually moves
            deadline = time.time() + 25
            after = before
            while time.time() < deadline:
                page.wait_for_timeout(700)
                after = page.evaluate(JS_METRICS)
                if after.get('Recall') != before.get('Recall'):
                    break
            page.wait_for_timeout(1200)
            after = page.evaluate(JS_METRICS)
            labels = ['Precision', 'Recall', 'F1', 'Specificity', 'Accuracy', 'Flagged as YES']
            delta = {k: (before.get(k), after.get(k)) for k in labels if before.get(k) != after.get(k)}
            assert delta, f'no labelled metric changed (before={before})'
            page.get_by_text('Confusion matrix at threshold').scroll_into_view_if_needed()
            page.wait_for_timeout(900)
            shot('09_bonus_threshold_moved.png')
            return (f'threshold {value_before} -> {rng.input_value()}; changed: '
                    + ', '.join(f'{k} {a} -> {b}' for k, (a, b) in delta.items()))

        step('bonus 3 slider moves and metrics update', slider)

        def experiments():
            page.get_by_text('All nine experiments (E01-E09)').scroll_into_view_if_needed()
            page.wait_for_timeout(1800)
            return shot('10_experiments.png')

        step('experiment tables visible', experiments)

        browser.close()

    ok = sum(1 for _, s, _ in steps if s)
    print(f'\n{ok}/{len(steps)} browser steps passed')
    return 0 if ok == len(steps) else 1


if __name__ == '__main__':
    sys.exit(main())
