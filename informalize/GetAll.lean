-- Copyright (c) Meta Platforms, Inc. and affiliates.
-- All rights reserved.

import Lean

open Lean Elab Command Term Meta PrettyPrinter Expr

def getAllConstants : Expr → MetaM (HashSet Name)
| .const name _ => pure $ mkHashSet.insert name
| .app f a => do
  let fConsts ← getAllConstants f
  let aConsts ← getAllConstants a
  pure $ fConsts.merge aConsts
| .lam _ ty body _ => do
  let tyConsts ← getAllConstants ty
  let bodyConsts ← getAllConstants body
  pure $ tyConsts.merge bodyConsts
| .forallE _ ty body _ => do
  let tyConsts ← getAllConstants ty
  let bodyConsts ← getAllConstants body
  pure $ tyConsts.merge bodyConsts
| .letE _ ty val body _ => do
  let tyConsts ← getAllConstants ty
  let valConsts ← getAllConstants val
  let bodyConsts ← getAllConstants body
  pure $ (tyConsts.merge valConsts).merge bodyConsts
| .proj name _ e => do pure $ (mkHashSet.insert name).merge (← getAllConstants e)
| .mdata _ expr => getAllConstants expr
| _ => pure mkHashSet

def defValue? : ConstantInfo → Option Expr
| .defnInfo {value := r, ..} => some r
| _                          => none

elab "#dump_env" : command => liftTermElabM do
  let env : Environment := ← getEnv
  let md := env.header.moduleNames
  for (c, i) in env.constants.map₂.toList do
    if i.hasValue && !i.isUnsafe then
      let delabed ← delab i.type
      let nms ← HashSet.toArray <$> (getAllConstants i.type)
      let ids := nms.map (Option.get! ∘ env.getModuleIdxFor?)
      let value := defValue? i
      let mnms := ids.map md.get!
      logInfo m!"{c} : {delabed} := {value} -- {nms} -- {mnms}\\n\\n"

#dump_env