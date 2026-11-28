"""Generate lifecycle stage-map SVG for README.

A horizontal pipeline showing which stages are done vs planned.
Outputs: assets/lifecycle.svg
Run:     python tools/gen_lifecycle.py
"""

svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 90" font-family="system-ui,-apple-system,sans-serif">
  <defs>
    <linearGradient id="done" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#127c72"/>
      <stop offset="100%" stop-color="#5ec4b6"/>
    </linearGradient>
    <linearGradient id="plan" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#3a3a3a"/>
      <stop offset="100%" stop-color="#555555"/>
    </linearGradient>
  </defs>

  <!-- Done stages -->
  <rect x="10"  y="20" width="100" height="50" rx="8" fill="url(#done)"/>
  <text x="60"  y="42" text-anchor="middle" fill="#fff" font-size="11" font-weight="600">Data</text>
  <text x="60"  y="58" text-anchor="middle" fill="#b0e8e0" font-size="9">DONE</text>

  <text x="118" y="50" fill="#5ec4b6" font-size="16">&gt;</text>

  <rect x="130" y="20" width="100" height="50" rx="8" fill="url(#done)"/>
  <text x="180" y="42" text-anchor="middle" fill="#fff" font-size="11" font-weight="600">Tokenizer</text>
  <text x="180" y="58" text-anchor="middle" fill="#b0e8e0" font-size="9">DONE</text>

  <text x="238" y="50" fill="#5ec4b6" font-size="16">&gt;</text>

  <rect x="250" y="20" width="100" height="50" rx="8" fill="url(#done)"/>
  <text x="300" y="42" text-anchor="middle" fill="#fff" font-size="11" font-weight="600">Architecture</text>
  <text x="300" y="58" text-anchor="middle" fill="#b0e8e0" font-size="9">DONE</text>

  <text x="358" y="50" fill="#5ec4b6" font-size="16">&gt;</text>

  <rect x="370" y="20" width="100" height="50" rx="8" fill="url(#done)"/>
  <text x="420" y="42" text-anchor="middle" fill="#fff" font-size="11" font-weight="600">Pretrain</text>
  <text x="420" y="58" text-anchor="middle" fill="#b0e8e0" font-size="9">v1</text>

  <text x="478" y="50" fill="#5ec4b6" font-size="16">&gt;</text>

  <rect x="490" y="20" width="100" height="50" rx="8" fill="url(#done)"/>
  <text x="540" y="42" text-anchor="middle" fill="#fff" font-size="11" font-weight="600">Evaluate</text>
  <text x="540" y="58" text-anchor="middle" fill="#b0e8e0" font-size="9">v1</text>

  <!-- Planned stages -->
  <text x="598" y="50" fill="#666" font-size="16">&gt;</text>

  <rect x="610" y="20" width="90" height="50" rx="8" fill="url(#plan)" stroke="#555" stroke-width="1" stroke-dasharray="4 2"/>
  <text x="655" y="42" text-anchor="middle" fill="#999" font-size="10">Cont. PT</text>
  <text x="655" y="58" text-anchor="middle" fill="#666" font-size="9">PLANNED</text>

  <text x="706" y="50" fill="#666" font-size="16">&gt;</text>

  <rect x="718" y="20" width="60" height="50" rx="8" fill="url(#plan)" stroke="#555" stroke-width="1" stroke-dasharray="4 2"/>
  <text x="748" y="42" text-anchor="middle" fill="#999" font-size="10">SFT</text>
  <text x="748" y="58" text-anchor="middle" fill="#666" font-size="9">PLANNED</text>

  <text x="784" y="50" fill="#666" font-size="16">&gt;</text>

  <rect x="796" y="20" width="60" height="50" rx="8" fill="url(#plan)" stroke="#555" stroke-width="1" stroke-dasharray="4 2"/>
  <text x="826" y="42" text-anchor="middle" fill="#999" font-size="10">Align</text>
  <text x="826" y="58" text-anchor="middle" fill="#666" font-size="9">PLANNED</text>

  <text x="862" y="50" fill="#666" font-size="16">&gt;</text>

  <rect x="874" y="20" width="60" height="50" rx="8" fill="url(#plan)" stroke="#555" stroke-width="1" stroke-dasharray="4 2"/>
  <text x="904" y="42" text-anchor="middle" fill="#999" font-size="10">Deploy</text>
  <text x="904" y="58" text-anchor="middle" fill="#666" font-size="9">PLANNED</text>
</svg>"""

with open("assets/lifecycle.svg", "w", encoding="utf-8") as f:
    f.write(svg)
print("saved assets/lifecycle.svg")
