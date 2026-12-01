# SideQuest Sundays · Week 1 `#i-shipped` Post

> Copy everything below the line into `#i-shipped` (verified ~1,650 chars, well under Discord's 2,000-character limit), and attach `docs/week1_checkin/cale_week1_explainer.mp4`.

---

**Cale · Week 1 Check-In**

Last Sunday I shared the Dec 20 goal for Cale: make Qwen3.5-2B shrink on the fly to fit any laptop, with no retraining. Back on Nov 22, our main idea was still an untested hunch.

This week we turned it into a working theory of how AI models shrink and what distillation is actually doing, which de-risks a lot of what comes next. Watch the 90-second video below (sound on!) for the walkthrough:

- **How surviving neurons cover deleted ones:** Neurons are one-sided gates. If a similar sibling ("twin") survives, it adds the deleted output when it fires. If only an opposing sibling ("rival") survives, the parent broadcasts broadly and the rival subtracts it back out whenever its gate triggers. One linear-algebra calculation balances twins, rivals, and parents smoothly.
- **2-part theory of distillation:** Shrinking plus retraining splits into pure wiring structure (calculated straight from weights) and fitting to data (volume knobs for common skills/words, up to overfitting).
- **Honest Milestone 1 progress:** On one ResNet-18 layer, pure weights recover 59% to 65% with zero data, zero training, and zero kept-neuron drift. Real-photo linear math hits 77% to 80% with zero training (beating 4,000-step retraining on small cuts and getting close on large ones), leaving ~15 to 19 points and two clear fixes to try next.

**Up next:** Close Milestone 1, then Milestone 2 (cascading across grandchildren, great-grandchildren, and deep layers, building on our first 27% zero-training CLIP test) toward Qwen3.5-2B for Dec 20.

*Prior work & credits: Cale's runtime (Gemma 3n) and an earlier ConvNeXt prototype existed before Nov 22; everything above was built this week. Inspired by Nick Cammarata's "Neural Networks Are Already Clean". Built with Claude Code and Gemini/Antigravity.*
