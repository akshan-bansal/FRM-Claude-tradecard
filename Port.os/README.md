# Port.os

Software for the GenMachine Ren 13-i4 AI appliance (Intel Core i3-4020Y, 8″ touchscreen).

| Folder | What it is |
|---|---|
| [agent](agent/README.md) | The device agent: management API, live sensor alerts, and the decision logic behind the apps. [scripts/](agent/scripts/README.md) holds the installer, OTA, PLC and speech scripts it calls |
| [genmachine-tests](genmachine-tests/README.md) | 8,000 tests across five realms. Mock mode runs anywhere; device mode tests the agent and the models. `capture.py` records the device corpus |
| [training](training/README.md) | Models trained across ten industrial sectors: two classifiers (trained), plus LLM, wake-word and detector kits with [free-GPU runbooks](training/colab/README.md) |

[RESULTS.html](RESULTS.html) summarizes what has been measured, and what is still blocked.
