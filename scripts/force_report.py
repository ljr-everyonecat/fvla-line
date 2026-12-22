"""Render the generated, fixed-input spring experiment as offline HTML."""

import argparse
import csv
import json
from pathlib import Path
from html import escape

LABELS = {"flat": "平面", "soft": "柔软起伏面", "ripple": "中等硬度起伏面", "firm": "较硬起伏面"}


def chart(folder, run):
    scene = run["scene"]
    name = scene["name"]
    label = LABELS[name]
    with (folder / (name + "-ab.csv")).open() as src:
        data = [
            [float(r[k]) for k in ("time_s", "x_mm", "open_n", "closed_n", "z_mm")]
            for r in csv.DictReader(src)
        ]
    if len(data) < 2:
        return f"<section><h2>{label} · 无完整扫查段</h2></section>"
    path = []
    for i, color in [(2, "#ba571e"), (3, "#006b76")]:
        points = " ".join(f"{50 + 8 * r[1]:.2f},{254 - 22 * r[i]:.2f}" for r in data)
        path.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.6"/>')
    ticks = "".join(
        f'<text x="38" y="{259 - 22 * i}" text-anchor="end">{i}</text>' for i in [0, 3, 5.5, 8, 10]
    )
    ticks += "".join(
        f'<text x="{50 + 8 * i}" y="276" text-anchor="middle">{i}</text>' for i in range(0, 101, 20)
    )
    a, b = run["open_loop"], run["closed_loop"]
    return f"""<section><h2>{label} · {"完成并抬离" if run["passed"] else "未通过"}</h2>
    <p>起伏幅度 {scene["amplitude_mm"]} mm，刚度 {scene["stiffness_n_mm"]} N/mm，传感器模拟延迟 {scene["delay_ticks"] * 5} ms。</p>
    <b class="a">固定深度 {a["in_band_pct"]:.1f}%</b>　<b class="b">闭环 {b["in_band_pct"]:.1f}%</b>　闭环力范围 {b["min_n"]:.2f}–{b["peak_n"]:.2f} N
    <svg viewBox="0 0 920 294" role="img" aria-label="{label}的压紧力随横向位置变化">
    <rect x="50" y="78" width="800" height="110" fill="#e0f3ec"/>
    <path d="M50 25V254H850" fill="none" stroke="#84959f"/>
    <text x="18" y="16">N</text>{ticks}<text x="870" y="276">mm</text>{"".join(path)}
    <line x1="50" x2="50" y1="25" y2="254" stroke="#233f5f" stroke-dasharray="5 4"/></svg>
    <input type="range" aria-label="查看{label}采样值" min="0" max="{len(data) - 1}" value="0">
    <output></output><script type="application/json">{json.dumps(data, allow_nan=False)}</script></section>"""


def render(folder):
    report = json.loads((folder / "summary.json").read_text())
    if report["mode"] != "spring_simulation_only" or report["dt_s"] != 0.005:
        raise ValueError("Expected the 5 ms synthetic bench")
    sections = "".join(chart(folder, r) for r in report["cases"])
    names = {
        "steep": "起伏过陡",
        "lag": "反馈延迟 30 ms",
        "lost": "失去接触",
        "overload": "轴向力超限",
        "policy": "模型断流",
        "stale": "力数据过期",
    }
    stops = "".join(
        f"<li>{names[r['fault']]}　{('已停' if r['stopped_ack'] and r['reason'] else '待查')}　{escape(str(r['reason']))}</li>"
        for r in report["stress"]
    )
    return (
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>假人直线扫查 · 力反馈仿真</title>
    <style>body{background:#f6f8fb;color:#18364c;max-width:940px;margin:30px auto;padding:0 18px;font:17px/1.65 sans-serif}
    h1,h2{line-height:1.35}h2{font-size:22px;margin:0}section{background:white;padding:22px;margin:20px 0;border-top:3px solid #124667}
    svg,input,output{display:block;width:100%}svg{margin-top:16px;font:15px sans-serif;fill:#40526a}input{accent-color:#006b76;cursor:pointer}
    output{font-variant-numeric:tabular-nums;margin-top:9px}.a{color:#a74c18}.b{color:#006b76}</style>
    <h1>假人直线扫查的力反馈仿真</h1>
    <p>虚拟弹簧表面，使用合成轨迹和模拟传感器，没有加载训练权重或驱动机器人。橙线是同位置固定深度的参考值，青线是根据上一时刻反馈调力后的仿真值。浅绿色表示 3–8 N。</p>
    <p>占比按平扫段时间计算，包含停顿，不含接近和抬离。拖动滑块可逐点查看。不能用本页推断实机通过率或原版模型的表现。</p>"""
        + sections
        + """
    <h2>模拟故障与边界</h2><ul>"""
        + stops
        + """</ul><script>
    for(const slider of document.querySelectorAll('input')){
      const s=slider.parentNode, data=JSON.parse(s.querySelector('script').textContent);
      function update(){const [t,x,a,b,z]=data[+slider.value],line=s.querySelector('line');
        for(const k of ['x1','x2'])line.setAttribute(k,50+8*x);
        s.querySelector('output').textContent='平扫 '+(t-data[0][0]).toFixed(3)+' s　横移 '+x.toFixed(2)+' mm　固定深度 '+a.toFixed(2)+' N　闭环 '+b.toFixed(2)+' N　轴向位置 '+z.toFixed(2)+' mm'}
      slider.oninput=update;update()
    }</script></html>"""
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    result = render(args.folder)
    with (args.folder / "force.html").open("x", encoding="utf-8") as out:
        out.write(result)
