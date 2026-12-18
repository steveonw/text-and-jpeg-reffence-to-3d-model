"""Experimental gate v2: allow replacement of an unmeasured singleton only if
the resulting atomic patch preserves all observed foreground and measured hits.
Never monkey-patch 09A.5 / 09A.6 / 09A.7 historical gate.
"""
from dataclasses import replace
import numpy as np
from agent_trial import verify
from fixture_edits import json_hash, hash_grid, dry_run, require, rollback

def verify_v2(base,proposal,ev,additional):
    # Old gate already checks no new per-ray foreground loss, including extra
    # masks, no new range violations, certified subtraction/addition, topology.
    # Retain actual measured hits as immutable; remove ONLY static candidate
    # singleton protection, not the resulting foreground requirement.
    changed=replace(ev,protected=ev.occupied&base)
    result,v=verify(base,proposal,changed,additional)
    return result,v

def commit_v2(base,proposal,ev,additional):
    result,v=verify_v2(base,proposal,ev,additional)
    require(v['eligible'],'Rejected edit')
    receipt=dict(gate='singleton_replacement_v2_experimental',proposal=proposal,verdict=v,proposal_sha256=json_hash(proposal))
    require(np.array_equal(rollback(result,receipt),base),'Rollback failed')
    return result,receipt

def replay_v2(base,entry,ev,additional):
    result,receipt=commit_v2(base,entry['proposal'],ev,additional)
    require(receipt==entry,'Receipt changed')
    return result
