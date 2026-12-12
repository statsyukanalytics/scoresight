"""Map HockeyTech Game Center elapsed times to ScoreSight countdown evidence."""

import re

from .align import align


def league_timeline(observations, data, league, game_id, duration=None):
    if (
        league not in ("ahl", "ohl", "whl", "qmjhl")
        or data.get("league") != league
        or data.get("game_id") != game_id
        or not data.get("events")
    ):
        raise ValueError("Missing or mismatched Game Center log")
    players = {}
    game = {"id": game_id}
    for side in ("home", "away"):
        game[side + "Team_id"] = data[side]["id"]
        game[side + "Team_abbrev"] = data[side]["abbrev"]
    records = []
    for i, item in enumerate(data["events"], 1):
        d = item["details"]
        kind = item["event"].replace("_", "-")
        period_id = str((d.get("period") or {}).get("id") or "")
        period = int(period_id) if period_id.isdecimal() else 0
        clock = str(d.get("time", ""))
        # Overtime duration varies by competition and stage. Preserve those
        # records for review without applying an NHL regular-season OT clock.
        timed = 1 <= period <= 3 and re.fullmatch(r"(?:[01]?\d:[0-5]\d|20:00)", clock)
        row = dict(
            game_id=game_id,
            event_id=i,
            sort_order=i,
            type_desc_key=kind,
            period_number=period,
            period_type="REG" if period in (1, 2, 3) else "OTHER",
            time_in_period=clock.zfill(5) if timed else None,
            details=d,
        )
        if timed:
            minutes, seconds = map(int, clock.split(":"))
            row["time_remaining"] = "%02d:%02d" % divmod(
                1200 - 60 * minutes - seconds, 60
            )
        team = (d.get("team") or d.get("againstTeam") or {}).get("id")
        row["eventOwnerTeamId"] = (
            team or d.get("shooterTeamId") or d.get("teamId") or d.get("team_id")
        )

        def participant(role, person):
            if not isinstance(person, dict) or not person.get("id"):
                return
            pid = person["id"]
            players[pid] = dict(
                playerId=pid, name="#" + str(person.get("jerseyNumber") or pid)
            )
            row[role + "PlayerId"] = pid

        for field, role in [
            ("scoredBy", "scoring"),
            ("shooter", "shooting"),
            ("goalie", "goalieInNet"),
            ("takenBy", "committedBy"),
            ("servedBy", "servedBy"),
            ("player", "hitting"),
            ("onPlayer", "hittee"),
            ("goalieComingIn", "incoming"),
            ("goalieGoingOut", "outgoing"),
        ]:
            participant(role, d.get(field))
        for n, person in enumerate((d.get("assists") or [])[:2], 1):
            participant(f"assist{n}", person)
        if kind == "faceoff":
            won = d.get("homeWin")
            if won in (1, 0, "1", "0"):
                home = won in (1, "1")
                row["eventOwnerTeamId"] = data["home" if home else "away"]["id"]
                participant(
                    "winning", d.get("homePlayer" if home else "visitingPlayer")
                )
                participant("losing", d.get("visitingPlayer" if home else "homePlayer"))
                if "winningPlayerId" in row:
                    row["reason"] = "Won by " + players[row["winningPlayerId"]]["name"]
            else:
                participant("home", d.get("homePlayer"))
                participant("away", d.get("visitingPlayer"))
        elif d.get("description") or d.get("shotType"):
            row["reason"] = d.get("description") or d.get("shotType")
        records.append(row)
    result = align(observations, records, [], duration=duration)
    result.update(
        league=league,
        nhl_game_id=game_id,
        pipeline_version="game-center-v1",
        context=dict(
            game=game,
            players=list(players.values()),
            provenance=dict(
                provider="HockeyTech Game Center", flo_event_id=data.get("flo_event_id")
            ),
        ),
        unavailable_context={"shifts": "Game Center did not supply shift intervals."},
    )
    result["note"] += " Game Center alignment covers regulation only."
    return result
