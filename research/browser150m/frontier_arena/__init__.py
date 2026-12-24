"""Suite M3: Frontier Hard Mobile & Web Gauntlet + External Benchmark Adapters.

Modules:
- apps_m3.py         : 4 brand-new unseen Frontier apps (BazaarLoop, VoyagerRail, VaultDesk, PulseMail)
- server.py          : Local threaded HTTP server hosting Suite M3 apps with dynamic traps
- suite_m3.py        : 20-task Suite M3 gauntlet (14 Local Hard + 3 MiniWoB++ + 3 Live Public Web) + FRONTIER_M3_FORBIDDEN
- miniwob_adapter.py : Native Playwright adapter for official Farama MiniWoB++ tasks
- live_web_adapter.py: Live public web sandbox adapter (SauceDemo, BooksToScrape, The-Internet, etc.)
- runner.py          : Unified runner & Gemini 2.5/3.x frontier evaluator
"""
