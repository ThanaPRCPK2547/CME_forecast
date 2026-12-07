
from pathlib import Path as _Path
import sys as _sys
_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)


import os
import json
import urllib.request
import urllib.parse
from datetime import datetime, timezone
import numpy as np
import cv2

from cme.cme_pipeline import CMEAutomationPipeline
from cme.cme_parameters import resize_to_512, stack_512_composite

def fetch_helioviewer_composite(output_dir="data/realtime"):
    os.makedirs(output_dir, exist_ok=True)
    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.strftime('%Y-%m-%dT%H:%M:%SZ')
    print(f"Current System Time (UTC): {now_utc.strftime('%Y-%m-%d %H:%M:%S')}")

    # 1. Query closest STEREO-A COR2
    print("\n1. Querying latest available STEREO-A COR2 (sourceId=29)...")
    url_cor2 = f'https://api.helioviewer.org/v2/getClosestImage/?date={now_iso}&sourceId=29'
    req_cor2_meta = urllib.request.Request(url_cor2, headers={'User-Agent': 'Mozilla/5.0'})
    meta_cor2 = json.loads(urllib.request.urlopen(req_cor2_meta, timeout=20).read())
    date_cor2 = meta_cor2['date']
    date_cor2_iso = date_cor2.replace(' ', 'T') + 'Z'
    print(f"   -> Latest STEREO-A COR2 Observation: {date_cor2} UTC")

    # 2. Query synchronized SOHO LASCO C2 anchored to COR2 time
    print("2. Synchronizing SOHO LASCO C2 (sourceId=4)...")
    url_c2 = f'https://api.helioviewer.org/v2/getClosestImage/?date={date_cor2_iso}&sourceId=4'
    req_c2_meta = urllib.request.Request(url_c2, headers={'User-Agent': 'Mozilla/5.0'})
    meta_c2 = json.loads(urllib.request.urlopen(req_c2_meta, timeout=20).read())
    date_c2 = meta_c2['date']
    date_c2_iso = date_c2.replace(' ', 'T') + 'Z'
    print(f"   -> Synchronized SOHO LASCO C2 Observation: {date_c2} UTC")

    # Check time delta
    dt_cor2 = datetime.strptime(date_cor2, '%Y-%m-%d %H:%M:%S')
    dt_c2 = datetime.strptime(date_c2, '%Y-%m-%d %H:%M:%S')
    time_diff_min = abs((dt_cor2 - dt_c2).total_seconds()) / 60.0
    print(f"   -> Observation Synchronization Delta: {time_diff_min:.1f} minutes")

    # 3. Fetch matched-scale screenshots (imageScale=15, 512x512 each)
    print("\n3. Downloading matched coronagraph screenshots (imageScale=15)...")
    p_cor2 = {'date': date_cor2_iso, 'imageScale': '15', 'layers': '[29,1,100]', 'x0': '0', 'y0': '0', 'width': '512', 'height': '512', 'display': 'true'}
    req_cor2_img = urllib.request.Request('https://api.helioviewer.org/v2/takeScreenshot/?' + urllib.parse.urlencode(p_cor2), headers={'User-Agent': 'Mozilla/5.0'})
    raw_cor2 = urllib.request.urlopen(req_cor2_img, timeout=30).read()
    arr_cor2 = cv2.imdecode(np.frombuffer(raw_cor2, np.uint8), cv2.IMREAD_COLOR)

    p_c2 = {'date': date_c2_iso, 'imageScale': '15', 'layers': '[4,1,100]', 'x0': '0', 'y0': '0', 'width': '512', 'height': '512', 'display': 'true'}
    req_c2_img = urllib.request.Request('https://api.helioviewer.org/v2/takeScreenshot/?' + urllib.parse.urlencode(p_c2), headers={'User-Agent': 'Mozilla/5.0'})
    raw_c2 = urllib.request.urlopen(req_c2_img, timeout=30).read()
    arr_c2 = cv2.imdecode(np.frombuffer(raw_c2, np.uint8), cv2.IMREAD_COLOR)

    # 4. Keep the full downloaded frames, resize each to 512x512, stack 1024x512
    gray_cor2 = cv2.cvtColor(resize_to_512(arr_cor2), cv2.COLOR_BGR2GRAY)
    gray_c2 = cv2.cvtColor(resize_to_512(arr_c2), cv2.COLOR_BGR2GRAY)
    comp_bgr = stack_512_composite(gray_cor2, gray_c2)

    time_str = dt_cor2.strftime('%Y%m%d_%H%M%S')
    filename = f'combined_{time_str}_stereo-COR2A_lasco-C2.jpg'
    image_path = os.path.join(output_dir, filename)
    cv2.imwrite(image_path, comp_bgr)
    print(f"   -> Composite saved: {image_path} (1024x512, 1:1 circular aspect ratio)")
    return {
        'image_path': image_path,
        'filename': filename,
        'date_cor2': date_cor2,
        'date_c2': date_c2,
        'sync_delta_min': time_diff_min,
    }


def run_realtime_monitor(output_dir="data/realtime", pipeline=None):
    print("=" * 75)
    print("AI CME REAL-TIME SPACE WEATHER MONITOR (HELIOVIEWER API)")
    print("=" * 75)
    fetch = fetch_helioviewer_composite(output_dir=output_dir)
    image_path = fetch['image_path']
    time_str = os.path.splitext(fetch['filename'])[0].replace('combined_', '').split('_stereo')[0]

    print("\n4. Running AI CME Segmentation & 3D GCS Modeling Pipeline...")
    if pipeline is None:
        pipeline = CMEAutomationPipeline(enable_gcs=True)
    res = pipeline.process_image(image_path, save_overlay=True)

    print("\n" + "=" * 75)
    print("REAL-TIME SPACE WEATHER ASSESSMENT REPORT")
    print("=" * 75)
    print(f"Observation Time   : {res.get('timestamp_str')}")
    print(f"Coronagraph File   : {res.get('filename')}")
    print(f"2D Detection       : PA={res.get('central_pa')}, Angular Width={res.get('angular_width')} deg, R_max={res.get('leading_edge_r')} Rs")
    print(f"CME Pixel Count    : {res.get('cme_pixel_count')} px (Quadrants: {res.get('quadrant_count')})")
    print(f"Full Halo Status   : {'YES (Earth-Directed Cone)' if res.get('gcs_is_halo_mode') else 'NO (Limb / Quiescent)'}")
    if res.get('gcs_lon') is not None:
        print(f"3D GCS Coordinates : Lon={res.get('gcs_lon'):.1f} deg, Lat={res.get('gcs_lat'):.1f} deg")
        print(f"3D Shell Sizing    : Height={res.get('gcs_height'):.2f} Rs, Half-Angle={res.get('gcs_half_angle'):.1f} deg, Kappa={res.get('gcs_aspect_ratio'):.2f}")
        print(f"Mean Fit IoU       : {res.get('gcs_mean_iou'):.4f}")
        hazard_str = str(res.get('gcs_hazard_level', 'N/A')).encode('ascii', 'replace').decode('ascii')
        print(f"Earth Hazard Alert : {hazard_str}")
        print(f"Earth-Directed     : {res.get('gcs_earth_directed')}")

    out_overlay = f"output_results/result_combined_{time_str}_stereo-COR2A_lasco-C2.png"
    print(f"\nVisual 4-panel assessment plot exported to: {out_overlay}")
    print("=" * 75)
    return res


if __name__ == '__main__':
    run_realtime_monitor()
