# `web/` — หน้า GISTDA Tracker

ไฟล์หลักมีแค่สองชิ้น:

| ไฟล์ | ใช้ทำอะไร |
|---|---|
| `gistda_ops.html` | หน้าเดียว: CSS + HTML + JS |
| `earth_day.jpg` | แผนที่พื้นผิวโลก โหลดจาก `/earth_day.jpg` |

เสิร์ฟด้วย `python gistda_web_server.py` ที่รากโปรเจกต์ ไม่เปิดไฟล์ HTML ตรงๆ เพราะต้องมี `/api/*`

## จุดที่แก้บ่อยใน `gistda_ops.html`

- เลย์เอาต์: `#left-panel` `#stage` `#right-panel` `#stage-hud`
- คลื่น: `waveSnapshots`, `drawHelio`, `drawCmeCap3d`, `SIM_HOURS_PER_SEC`
- สีสถานะ: `toneClass`, `applySpace`
- โลก: `drawEarth`, `projectedGlobe`, `subsolarPoint`

รายละเอียดส่งต่อทั้งระบบอยู่ที่ `docs/HANDOFF.md`
