---
name: physical-ai-doctor
description: Diagnose a robot or edge-AI computer (NVIDIA Jetson, or Linux with an NVIDIA GPU) when the AI stack is slow or broken — CUDA/TensorRT/JetPack mismatches, CPU-only PyTorch, pip CUDA wheels shadowing JetPack, NumPy/OpenCV/ONNX Runtime conflicts, power mode, OpenMP spin-waiting, cameras, serial devices, ROS 2. Use when the user reports low FPS, "CUDA not available", CUBLAS errors, import errors after pip install, or asks to check a Jetson setup.
---

# physical-ai-doctor

1. Run the doctor on the machine that has the problem (over SSH if needed) and read the JSON:

   ```bash
   physical-ai-doctor --json            # add --python <venv>/bin/python if the robot uses a virtualenv
   ```

   If the user mentions low FPS in a running program, also pass `--pid <pid of that program>`.
   If they point at the robot's code folder, pass `--project <folder>`.

2. Report the FAIL results first, then WARN, in plain words: what is wrong, why it matters (use the
   `details` text — it carries measured numbers), and the `fix` commands.

3. The doctor is read-only; fixes are not. Show each fix command and ask before running it. Never run
   `sudo` commands, change the power mode, or uninstall packages without the user's explicit yes.

4. After fixes, run the doctor again and show which checks changed.
