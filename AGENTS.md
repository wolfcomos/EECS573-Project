# AGENTS.md

## Cursor Cloud specific instructions

### Overview

DAMOV is a C++ CPU/memory simulator (ZSim + Ramulator) for studying data movement bottlenecks and Processing-In-Memory (PIM) architectures. It is **not** a web app — there is no frontend, backend, or database. The core workflow is: edit C++ source -> compile -> run simulations -> parse stats.

### Critical: Docker is required

Intel Pin 2.14 and the C++ codebase are **incompatible with Ubuntu >= 20.04** (and modern gcc). All compilation and simulation must happen inside the Docker container `gfojunior/damov:latest`. The host environment has native build dependencies installed for IDE support only.

### Starting Docker

```bash
sudo dockerd &>/tmp/dockerd.log &
sleep 3
sudo sysctl -w kernel.shmmax=1073741824
sudo docker start damov 2>/dev/null || sudo docker run --privileged -d --name damov -v /workspace:/workspace_host gfojunior/damov:latest tail -f /dev/null
```

### Build (inside Docker container)

```bash
# Full rebuild from workspace source:
sudo docker exec -w /workspace_host/simulator damov bash -c '
  export PINPATH=$(pwd)/pin
  export LIBCONFIGPATH=$(pwd)/libconfig
  export RAMULATORPATH=$(pwd)/ramulator
  cd $RAMULATORPATH && make libramulator.so && cd ..
  scons -j$(nproc)
'

# Rebuild ZSim only (after editing simulator C++ code):
sudo docker exec -w /workspace_host/simulator damov bash -c '
  export PINPATH=$(pwd)/pin
  export LIBCONFIGPATH=$(pwd)/libconfig
  export RAMULATORPATH=$(pwd)/ramulator
  scons -j$(nproc)
'
```

### Running a simulation

```bash
sudo docker exec -w /workspace_host/simulator damov ./build/opt/zsim <config_file.cfg>
```

### CRLF gotcha

Many files in the repo have CRLF line endings (notably `libconfig/configure`, `libconfig/libtool`, `ramulator-configs/*.cfg`). If you get "bad interpreter" or Ramulator assertion failures about token parsing, run `sed -i 's/\r$//' <file>` on the offending files.

### Key paths inside Docker

- Pre-compiled simulator: `/DAMOV/simulator/build/opt/zsim`
- Pre-installed workloads: `/DAMOV/workloads/`
- Workspace mount: `/workspace_host/`

### No automated test suite

This project has no unit test framework or CI pipeline. "Testing" means compiling the simulator and running a short simulation. See the README for the full end-to-end example (STREAM Copy workload).

### Lint

There is no configured linter. The C++ code uses `-Wall -w` (warnings suppressed). Python scripts use Python 2 syntax.

### Stats parsing

```bash
sudo docker exec -w /workspace_host/simulator damov python scripts/get_stats_per_app.py zsim_stats/<path_to_output>.zsim.out
```
