# Two images from one file:
#   policy – ROS 2 + onnxruntime only. The part that would run on a robot.
#   sim    – adds MuJoCo + Playground (G1 model) for the simulated robot.
ARG ROS_DISTRO=jazzy

FROM ros:${ROS_DISTRO}-ros-base AS base
SHELL ["/bin/bash", "-c"]
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3-venv python3-pip git \
 && rm -rf /var/lib/apt/lists/*
# Same setup as the README: a venv that can still see the ROS Python packages.
RUN python3 -m venv --system-site-packages /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir onnxruntime setuptools colcon-common-extensions

# Build the ROS package (with the venv Python, so the nodes find onnxruntime).
FROM base AS ws
WORKDIR /ws
COPY ros2_ws/src src
RUN source /opt/ros/${ROS_DISTRO}/setup.bash && python -m colcon build

FROM base AS policy
COPY --from=ws /ws/install /ws/install
COPY policies /policies
COPY docker/entrypoint.sh /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]

FROM base AS sim
RUN pip install --no-cache-dir "playground==0.2.0" "jax==0.9.2" \
      "mujoco==3.16.0" "mujoco-mjx==3.16.0"
# Download the G1 meshes at build time, so the container starts offline.
RUN python -c "from mujoco_playground._src import mjx_env; mjx_env.ensure_menagerie_exists()"
COPY --from=ws /ws/install /ws/install
COPY docker/entrypoint.sh /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
