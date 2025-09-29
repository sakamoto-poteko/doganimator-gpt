from animodule import Animator, load_plan

plan = load_plan("plan.json")
anim = Animator(
    background_path=plan.get("background"), canvas_size=None, quality="high"
)
# Optionally override fps/duration here:
anim.render_to(plan=plan, output_path="out.mp4", fps_override=None)

# animate("background.jpg", "dog.gif", "plan.json", "demo.mp4", size="1280x720")
