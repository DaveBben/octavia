# Octavia: a private, offline voice assistant that replaces the Google Home

Owner: David Bennett · Status: draft · Date: 2026-12-12
Release: Phase 1 (first stage of delivery), by 2027-01-12: one room runs on Octavia with its Google Home unplugged (R-1 to R-9, R-11). Phase 2, no date: the remaining rooms (R-10).

## Problem

The household controls its lights and asks questions through Google Home speakers. Three things are wrong with that:

- **Privacy:** every request is recorded and sent to Google.
- **Reliability:** it misunderstands or drops commands, and when the internet or Google's service changes, it breaks.
- **Control:** the household cannot change how it behaves. The owner wants to own the assistant, and building it is part of the point.

The lights are already managed by Home Assistant (HA), the open-source home automation server running in the house. HA can switch any light, or every light in an *area* (HA's name for a room or zone, such as "kitchen"). So the lights do not need replacing, only the voice in front of them.

Last real case: unknown. The owner can supply a recent misheard or dropped command.

## Users

- **Household member:** switches lights in a room, or all of a room, by voice, without learning set phrases, and asks the everyday questions they ask Google Home now (the weather, a general fact).
- **Owner (David):** builds, runs and repairs Octavia, and adds rooms over time.

## Goals

- The household stops using the Google Home in the first room, because Octavia meets the success measures below.
- No household speech leaves the home network (the devices on the house's own router, not the internet).
- Lights keep working by voice when the internet is down.

## Non-goals

- Music, podcasts or radio playback.
- Timers, alarms, reminders, shopping lists or calendars.
- Calls, intercom or broadcasting between rooms.
- Telling household members apart by voice, or per-person permissions.
- Controlling devices other than lights (locks, thermostats, media).
- Brightness, colour or saved scenes (mood lighting). Lights are only switched on or off.
- Up-to-the-minute knowledge such as news, sports scores or prices. General knowledge is whatever an offline model already knows.
- Replacing Home Assistant or changing how it is set up.
- Rooms beyond the first, in phase 1.

## Success measures

- Speed: time from the end of a light command to the light changing — baseline unknown (measure the Google Home in the first room) — target under 1.5 seconds for 19 in 20 commands by 2027-01-12 — measured by Octavia's own timing log against the light's state change in HA.
- Accuracy: light and area commands that do what was asked — baseline unknown (measure the Google Home) — target 19 in 20 by 2027-01-12 — measured over one week of real household use, from Octavia's log of each command, checked against HA's history and household reports of misses.
- Replacement: days the first room's Google Home stays unplugged — baseline 0 — target 30 days in a row, with no one asking to plug it back in, by 2027-02-12 — recorded by the owner.
- Privacy: household audio or text sent outside the home network — baseline every request — target none, ever — measured by a network capture during a week of use showing only weather requests leave.

## Requirements

- **R-1:** A household member can start a request hands-free by saying a wake word (a fixed word that tells Octavia to listen), from anywhere in the first room.
- **R-2:** A household member can turn a named light on or off.
- **R-3:** A household member can turn every light in an area on or off.
- **R-4:** A household member can ask a general-knowledge question and hear a spoken answer.
- **R-5:** A household member can ask for the current weather or today's and tomorrow's forecast for the home's location and hear a spoken answer.
- **R-6:** Octavia understands the household's own wording for a request, not only fixed phrases.
- **R-7:** Octavia says so out loud when it did not understand, could not reach a light, or cannot answer, and never fails silently.
- **R-8:** No household speech, or text made from it, leaves the home network. Only the request for weather data does, and it carries the home's location and nothing the household said.
- **R-9:** Light and area control (R-2, R-3) works when the internet is down.
- **R-10:** A new room can be added without rebuilding Octavia.
- **R-11:** Lights and areas added or renamed in Home Assistant can be named by voice without changing Octavia.

## Constraints

- Built by the owner, rather than set up from Home Assistant's own voice feature (Assist). Recorded as the owner's choice; Assist can still serve as a reference.
- Fully offline apart from weather data: no cloud speech recognition, speech synthesis or language model.
- Runs on hardware in the house, with under 8 GB of VRAM for any language model. The budget is unknown (owner to set).
- Uses the existing Home Assistant setup as the only way to switch lights.
- Deadline: phase 1 by 2027-01-12.
- Must work for every household member, including anyone with an accent. Who is in the household is unknown (owner to list).

## Life after launch

The owner runs, monitors and repairs Octavia and pays for its hardware and electricity. The cost to run is unknown until the hardware is chosen. When lights or areas change in Home Assistant, Octavia follows on its own (R-11). The software that hears, answers and speaks is updated by the owner when they choose, never automatically.

## Who must agree

- Owner (David): agrees every change to this PRD. No wait.
- Household members: agree that the first room's Google Home can be unplugged. No wait.

## Risks and assumptions

- An offline language model answers general questions well enough, and offline speech recognition meets the 1.5-second and 19-in-20 targets — the owner has confirmed both from experience, so no spike is planned. Found wrong if the success measures miss in the first week of use.
- A language model that fits in under 8 GB of VRAM (graphics-card memory) can pick the right action for a request quickly enough — a spike (a short, throwaway experiment that answers one question) finds the fastest such model before stories S-1 to S-4 are built.
- One month is enough for a from-scratch build — found out after the spike; if not, phase 1 drops R-4 or moves the date.
- The household accepts a new wake word — found out in the first week of use.

## Open questions

- What budget is available beyond the existing hardware? — owner — Life after launch.
- Who is in the household, and do any speak languages other than English? — owner — R-6, Users.
- Which room is first? — owner — Release.
- What is the wake word? — owner and household — R-1.
- What are the Google Home's speed and accuracy today? — owner, by measuring — Success measures baselines.
- Are the non-goals right, especially timers? — owner — Non-goals.
- How far from the speaker must the wake word work? — owner, once the first room is chosen — R-1.
- How fast and how often right must general-knowledge and weather answers be? — owner, after the spike — R-4, R-5, Success measures.

## Stories

- Spike: fastest function-calling model under 8 GB VRAM (https://github.com/DaveBben/octavia/issues/1) — blocks the stories below except the last
- S-2 Turn all lights in an area on or off (https://github.com/DaveBben/octavia/issues/3) — covers R-1, R-3, R-6, R-7, R-8, R-9, R-11; first story, carries the groundwork
- S-1 Turn a named light on or off by voice (https://github.com/DaveBben/octavia/issues/2) — covers R-2, R-6, R-7, R-8, R-9, R-11
- S-3 Ask for the weather (https://github.com/DaveBben/octavia/issues/4) — covers R-5, R-6, R-7, R-8
- S-4 Ask a general-knowledge question (https://github.com/DaveBben/octavia/issues/5) — covers R-4, R-6, R-7, R-8
- S-5 Add Octavia to another room (https://github.com/DaveBben/octavia/issues/6) — covers R-10, phase 2
