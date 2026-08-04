"""
Local backend for the Armstrong-number dashboard.

Runs the real search (same pipeline_search / branch_bound code used
everywhere else in this project) in a background thread, and exposes its
live progress over a tiny polling API:

  GET  /                 -> the dashboard page
  POST /run   {min_d,max_d} -> starts a search over that digit-length range
  POST /stop              -> requests the running search stop between steps
  GET  /status             -> current progress snapshot (JSON)

The frontend polls /status every few hundred ms and renders whatever
comes back -- there's no simulation or replay involved, this is the
actual computation happening on this machine.
"""
import threading
import time
import multiprocessing as mp
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

app = FastAPI()

# Digit-lengths >= this use branch-and-bound (fast there); below it, GPU
# search (see cli.py for the same threshold, chosen from real benchmarks).
BB_MIN_D = 56

state_lock = threading.Lock()


def fresh_state():
    return {
        'running': False,
        'done': False,
        'min_d': None,
        'max_d': None,
        'current_d': None,
        'current_method': None,
        'current_total': 0,
        'current_checked': 0,
        'base_checked': 0,        # sum of totals for digit-lengths already finished
        'grand_total': 0,
        'found': [],              # [{d, number, method}]
        'completed_digits': [],   # [{d, total, time, found_count, method}]
        'error': None,
        'warning': None,
        'start_time': None,
        'elapsed': 0.0,
        'stop_requested': False,
    }


state = fresh_state()


class RunRequest(BaseModel):
    min_d: int
    max_d: int


class StopRequested(Exception):
    pass


def run_search(min_d, max_d, pool):
    from core import total_multisets, digits_exceed_bound
    from pipeline_search import search_digit_length_pipelined
    from branch_bound import find_armstrong_numbers

    def check_stop():
        with state_lock:
            if state['stop_requested']:
                raise StopRequested()

    try:
        for d in range(min_d, max_d + 1):
            check_stop()
            if digits_exceed_bound(d):
                continue

            total = total_multisets(d)
            t0 = time.time()

            if d >= BB_MIN_D:
                with state_lock:
                    state['current_d'] = d
                    state['current_method'] = 'branch_bound'
                    state['current_total'] = total
                    state['current_checked'] = 0

                found = find_armstrong_numbers(d)
                dt = time.time() - t0

                with state_lock:
                    state['base_checked'] += total
                    state['current_checked'] = total
                    for n in found:
                        state['found'].append({'d': d, 'number': str(n), 'method': 'branch & bound'})
                    state['completed_digits'].append(
                        {'d': d, 'total': total, 'time': dt, 'found_count': len(found), 'method': 'branch_bound'})
            else:
                def cb(dd, checked, tot):
                    check_stop()
                    with state_lock:
                        state['current_d'] = dd
                        state['current_method'] = 'gpu'
                        state['current_total'] = tot
                        state['current_checked'] = checked

                _, checked, found = search_digit_length_pipelined(
                    d, batch_size=8_000_000, pool=pool, progress_cb=cb)
                dt = time.time() - t0

                with state_lock:
                    state['base_checked'] += total
                    state['current_checked'] = total
                    for n in found:
                        state['found'].append({'d': d, 'number': str(n), 'method': 'GPU search'})
                    state['completed_digits'].append(
                        {'d': d, 'total': total, 'time': dt, 'found_count': len(found), 'method': 'gpu'})

    except StopRequested:
        with state_lock:
            state['warning'] = f'Stopped by user at d={state["current_d"]}.'
    except Exception as e:
        with state_lock:
            state['error'] = f'{type(e).__name__}: {e}'
    finally:
        with state_lock:
            state['running'] = False
            state['done'] = True
            state['elapsed'] = time.time() - state['start_time']


@app.post('/run')
def run(req: RunRequest):
    from core import total_multisets, digits_exceed_bound

    with state_lock:
        if state['running']:
            return JSONResponse({'ok': False, 'error': 'A search is already running.'}, status_code=409)

    min_d, max_d = req.min_d, req.max_d
    if not (1 <= min_d <= max_d <= 60):
        return JSONResponse({'ok': False, 'error': 'digit range must be within 1..60'}, status_code=400)

    grand_total = sum(total_multisets(d) for d in range(min_d, max_d + 1) if not digits_exceed_bound(d))

    warning = None
    if any(40 <= d <= 53 for d in range(min_d, max_d + 1)):
        warning = ('digit-lengths 40-53 have no fast method on this machine -- '
                    'GPU search will run anyway but may take a very long time per digit-length.')

    with state_lock:
        state.clear()
        state.update(fresh_state())
        state['running'] = True
        state['min_d'] = min_d
        state['max_d'] = max_d
        state['grand_total'] = grand_total
        state['warning'] = warning
        state['start_time'] = time.time()

    pool = mp.Pool(processes=max(1, mp.cpu_count() - 1))

    def target():
        try:
            run_search(min_d, max_d, pool)
        finally:
            pool.close()
            pool.join()

    t = threading.Thread(target=target, daemon=True)
    t.start()
    return {'ok': True}


@app.post('/stop')
def stop():
    with state_lock:
        state['stop_requested'] = True
    return {'ok': True}


@app.get('/status')
def status():
    with state_lock:
        snap = dict(state)
        if snap['running'] and snap['start_time']:
            snap['elapsed'] = time.time() - snap['start_time']
    return snap


@app.get('/', response_class=HTMLResponse)
def index():
    return (Path(__file__).parent / 'dashboard.html').read_text(encoding='utf-8')


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8420, log_level='warning')
