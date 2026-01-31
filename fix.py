from pathlib import Path

src = Path("robot.urdf")
dst = Path("robot_fixed.urdf")

txt = src.read_text(encoding="utf-8", errors="ignore")

# Convert ROS + Windows paths to PyBullet-friendly paths
txt = txt.replace("package://assets\\", "assets/")
txt = txt.replace("package://assets/", "assets/")
txt = txt.replace("\\", "/")

dst.write_text(txt, encoding="utf-8")

print("Wrote", dst)