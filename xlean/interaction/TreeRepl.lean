-- Copyright (c) Meta Platforms, Inc. and affiliates.
-- All rights reserved.

import Lean
import Lean.Elab.Tactic

import Aesop.Tree
import Aesop.RuleTac
import Aesop.Search.Expansion.Basic
import Aesop.Search.Expansion
import Aesop.Tree.AddRapp
import Aesop.Options.Internal
-- import Aesop.Script.SScript
-- import Aesop.Script.StructureStatic
-- import Aesop.Script.OptimizeSyntax

open Lean
open Lean.Elab.Tactic
open Aesop
open Lean.Parser.Tactic (tacticSeq)

def printResponse {α : Type _} [ToJson α] (res : α) : IO Unit := do
  let json := (toJson res).pretty 99999999999999999
  println! "REPL> {json}"
  (← IO.getStdout).flush

structure Request where
  gid : Nat
  cmd : String
  -- prob : Float := 1.0
deriving FromJson, ToJson

structure GoalResponse where
  gid : Nat
  tacticState : String
deriving ToJson

instance : ToJson NodeState where
  toJson := fun x => toString x

structure Response where
  clusters : Option (List $ List GoalResponse) := none
  error : Option String := none
  rootState : NodeState := .unknown
  -- if .proven, loop should call the kernel check so that
  -- proofs withy .proven can be fully trusted
deriving ToJson

def getTacticStatePpsCurrentContext (grefs : Array GoalRef) : MetaM (HashMap GoalId String) := do
  let mut pps := HashMap.empty
  for gref in grefs do
    let goal ← gref.get
    pps := pps.insert goal.id $ (← Meta.ppGoal goal.preNormGoal).pretty
  return pps

namespace Response

def mkSuccess (clusters : Array MVarClusterRef) (pps : HashMap GoalId String) : TreeM Response := do
  let clusterResponses ← clusters.mapM (fun cref => do
    return (← (← cref.get).goals.mapM (fun gref => do
      let goalId := (← gref.get).id
      return GoalResponse.mk goalId.toNat (pps.find! goalId)
    )).toList)
  let rootState := (← (← get).root.get).state
  return {clusters := some clusterResponses.toList, rootState := rootState}

def mkInitial : TreeM Response := do
  let tree ← get
  let c ← tree.root.get
  let pps ← getTacticStatePpsCurrentContext c.goals
  mkSuccess #[tree.root] pps

end Response

def loop (tgt : Expr) (handler : Request → TreeM Response) (checkProof : Expr → Response → TreeM Response)
  : TreeM Unit := do
  -- Infinite tactic execution loop that triggers the kernel proof check when Aesop reports
  -- proof success.
  while true do
    let line ← (← IO.getStdin).getLine
    if line.trim == "exit" then
      break
    match (Json.parse line) with
    | .error err => throwError s!"[fatal] failed to parse JSON {err}"
    | .ok cmd =>
      match (fromJson? cmd : Except String Request) with
      | .error err => throwError s!"[fatal] parse_failed: data={err}"
      | .ok req => do
      let resp ← handler req
      let resp ← if (← (← get).root.get).state == .proven then
        checkProof tgt resp
      else
        pure resp
      printResponse resp

def ReplRuleName : RuleName :=
{
  name := `repl
  builder := .tactic
  phase := .unsafe
  scope := .global
}

def ReplRule : UnsafeRule :=
  {
    name := ReplRuleName
    indexingMode := .unindexed
    pattern? := none
    extra := ⟨⟨100.0⟩⟩
    tac := .tacGen `repl
  }

def addReplRapps (parentRef : GoalRef) (rule : RegularRule)
    (rapps : Array RuleApplication) : TreeM (RuleResult × Array MVarClusterRef) := do
  let parent ← parentRef.get
  let mut rrefs := Array.mkEmpty rapps.size
  let mut clusters := Array.mkEmpty $ rapps.size * 3
  for h : i in [:rapps.size] do
    let rapp := rapps[i]'h.2
    let successProbability :=
      parent.successProbability *
      (rapp.successProbability?.getD rule.successProbability)
    let rref ← addRapp {
      rapp with
      parent := parentRef
      appliedRule := rule
      successProbability }
    rrefs := rrefs.push rref
    for cref in (← rref.get).children do
      clusters := clusters.push cref

  rrefs.forM (·.markProven)
    -- `markProven` is a no-op if the rapp is not, in fact, proven. We must
    -- perform this computation after all rapps have been added to ensure
    -- that if one is proven, the others are all marked as irrelevant.

  let provenRref? ← rrefs.findM? λ rref => return (← rref.get).state.isProven
  if let (some _) := provenRref? then
    return (.proved rrefs, clusters)
  else
    return (.succeeded rrefs, clusters)

def getTacticStatePps (rrefs : Array RappRef) : MetaM (HashMap GoalId String) := do
  let stateBefore ← saveState
  let mut pps := HashMap.empty
  for rref in rrefs do
    let rapp ← rref.get
    for cref in rapp.children do
      for gref in (← cref.get).goals do
        let goal ← gref.get
        restoreState rapp.metaState
        pps := pps.insert goal.id $ (← Meta.ppGoal goal.preNormGoal).pretty
  restoreState stateBefore
  return pps

partial def hasSorry {m: Type → Type} [Monad m] [MonadMCtx m] (e : Expr) : m Bool :=
  return go (← getMCtx) e
where
  go (mctx : MetavarContext) (e : Expr) : Bool :=
    Option.isSome $ e.find? λ e =>
      if e.isSorry then
        true
      else if let .mvar mvarId := e then
        if let some ass := mctx.getExprAssignmentCore? mvarId then
          go mctx ass
        else if let some ass := mctx.dAssignment.find? mvarId then
          go mctx $ .mvar ass.mvarIdPending
        else
          false
      else
        false

unsafe def tacGenImplAux (suggestions : Array (String × Float)) : RuleTac := λ input => do
  let initialState ← saveState
  let mut apps := Array.mkEmpty suggestions.size
  let mut errors : Array (String × Exception) := Array.mkEmpty suggestions.size
  for (tacticStr, successProbability) in suggestions do
    initialState.restore
    let env ← getEnv
    try
      let some successProbability := Percent.ofFloat successProbability
        | throwError "invalid success probability '{successProbability}', must be between 0 and 1"
      let .ok stx :=
        Parser.runParserCategory env `tactic tacticStr (fileName := "<stdin>")
        | throwError "failed to parse tactic syntax{indentD tacticStr}"
      let postGoals := (← run input.goal (evalTactic stx) |>.run').toArray
      let postState ← saveState
      if let some proof ← getExprMVarAssignment? input.goal then
        if ← hasSorry proof then  -- Jannis' version = correct
        -- if proof.hasSorry then    -- grossly negligent
        -- if (← instantiateMVars proof).hasSorry then    -- slightly negligent
        -- see https://leanprover.zulipchat.com/#narrow/stream/270676-lean4/topic/Delayed-assigned.20mvars.20footgun
          throwError s!"generated proof contains sorry: {proof}"
      -- let step := {
      --   preState := initialState
      --   preGoal := input.goal
      --   tacticBuilders := #[return .unstructured ⟨stx⟩]
      --   postState, postGoals
      -- }
      let app : RuleApplication := {
        goals := postGoals
        postState
        successProbability? := successProbability
        -- scriptSteps? := none
        scriptBuilder? := none
      }
      -- apps := apps.push $ .ofLazyScriptStep step successProbability
      apps := apps.push app
    catch e =>
      errors := errors.push (tacticStr, e)
  if apps.isEmpty then throwError
    "Failed to apply any tactics generated. Errors:{indentD $ MessageData.joinSep (errors.toList.map (λ (tac, e) => m!"{tac}: {e.toMessageData}")) "\n"}"
  return ⟨apps⟩

def mkErrorResponse (err : String) : TreeM Response := do
  -- return {error := err, rootState := (← (← get).root.get).state}
  return {error := err, rootState := .unknown}

namespace Array

universe u v w

def anyOptionM {α : Type u} {m : Type u → Type v} [Monad m]
  (as : Array (Option α)) : m (Option α) := do
  let f : Option α → Option α → m (Option α) := (fun acc x => do
    match acc with
    | some _ => return acc
    | none => return x
  )
  as.foldlM f none

def anyOptionMapM {α : Type u} {β : Type v} {m : Type v → Type w} [Monad m]
  (f : α → m (Option β)) (as : Array α) : m (Option β) :=
do anyOptionM (← as.mapM f)

end Array

unsafe def findGoal (id : GoalId) (tree : Tree) : IO (Option GoalRef) := do
  traverseCluster (← tree.root.get)
  where
    traverseCluster (c : MVarCluster) : IO (Option GoalRef) :=
    c.goals.anyOptionMapM visitGoal

    traverseRapp (r : Rapp) : IO (Option GoalRef) :=
    r.children.anyOptionMapM (fun cref => do traverseCluster (← cref.get))

    traverseRapps (g : GoalRef) : IO (Option GoalRef) := do
      (← g.get).children.anyOptionMapM (fun rref => do traverseRapp (← rref.get))

    visitGoal (g : GoalRef) : IO (Option GoalRef) := do
      if (← g.get).id == id then
        return some g
      else
        traverseRapps g

def getProof? : TreeM (Option Expr) := do
  getExprMVarAssignment? (← getRootMVarId)

-- def structureScript (uscript : Script.UScript) (rootState : Meta.SavedState)
--     (rootGoal : MVarId) : TreeM (Option Script.SScript) := do
--   let rootGoalMVars ← rootState.runMetaM' rootGoal.getMVarDependencies
--   let tacticState := {
--     visibleGoals := #[⟨rootGoal, rootGoalMVars⟩]
--     invisibleGoals := ∅
--   }
--   let (script, _) ← uscript.toSScriptStatic tacticState
--   -- recordScriptGenerated $ .staticallyStructured perfect
--   return some script

-- open Lean.Elab.Tactic in
-- def checkRenderedScript (completeProof : Bool) (script : TSyntax ``tacticSeq) :
--     TreeM Unit := do
--   let initialState ← getRootMetaState
--   let rootGoal ← getRootMVarId
--   let go : TacticM Unit := do
--     setGoals [rootGoal]
--     evalTactic script
--     if completeProof && ! (← getUnsolvedGoals).isEmpty then
--       throwError "script executed successfully but did not solve the main goal"
--   try
--     show MetaM Unit from withoutModifyingState do
--       initialState.restore
--       go.run { elaborator := .anonymous, recover := false }
--         |>.run' { goals := [rootGoal] }
--         |>.run'
--   catch e => throwError
--     "{Check.script.name}: error while executing generated script:{indentD e.toMessageData}"

-- def traceScript (completeProof : Bool) : TreeM Unit := do
--   let uscript ← if completeProof then extractScript else extractSafePrefixScript
--   uscript.validate
--   let rootGoal ← getRootMVarId
--   let rootState ← getRootMetaState
--   let structuredScript? ← structureScript uscript rootState rootGoal
--   if let some structuredScript := structuredScript? then
--     let script ← structuredScript.render
--     let script ← `(tacticSeq| $script*)
--     let script ← optimizeSyntax script
--     -- if ← Check.script.isEnabled then
--     checkRenderedScript completeProof script
--     let fmt ← PrettyPrinter.ppCategory ``Lean.Parser.Tactic.tacticSeq script
--     let msgText := fmt.pretty (indent := 0) (column := 0)
--     dbg_trace msgText
--   else
--     let rootGoalMVars ← rootState.runMetaM' rootGoal.getMVarDependencies
--     let tacticState :=
--       { visibleGoals := #[⟨rootGoal, rootGoalMVars⟩], invisibleGoals := ∅ }
--     let uscript ← `(tacticSeq| $(← uscript.render tacticState):tactic*)
--     dbg_trace uscript
--     if ← Check.script.isEnabled then
--       throwError "{Check.script.name}: structuring the script failed"
--     else
--       logWarning m!"aesop: structuring the script failed. Reporting unstructured script."

def finalizeProof : TreeM Unit := do
  (← getRootMVarId).withContext do
    extractProof
    let (some proof) ← getProof? | throwError
      "aesop: internal error: root goal is proven but its metavariable is not assigned"
    if (← instantiateMVars proof).hasExprMVar then
      let inner :=
        m!"Proof: {proof}\nUnassigned metavariables: {(← Lean.Meta.getMVarsNoDelayed proof).map (·.name)}"
      throwError "aesop: internal error: extracted proof has metavariables.{indentD inner}"
    withOptions (·.setBool `pp.analyze true) do
      aesop_trace[proof] "Final proof:{indentExpr proof}"

def runRuleTac (tac : RuleTac) (ruleName : RuleName)
    (preState : Meta.SavedState) (input : RuleTacInput) :
    MetaM (Sum Exception RuleTacOutput) := do
  let result ←
    try
      Sum.inr <$> preState.runMetaM' do
        withMaxHeartbeats input.options.maxRuleHeartbeats do
          tac input
    catch e =>
      return Sum.inl e
  if ← Check.rules.isEnabled then
    if let (Sum.inr ruleOutput) := result then
      ruleOutput.applications.forM λ rapp => do
        if let (some err) ← rapp.check then
          throwError "{Check.rules.name}: while applying rule {ruleName}: {err}"
  return result

unsafe def handleStepImpl (req : Request) : TreeM Response := do
  match ← findGoal ⟨req.gid⟩ (← get) with
  | none => mkErrorResponse "invalid gid"
  | some gref => do
  let goal ← gref.get
  let suggestions := #[(req.cmd, 1.0)]
  let tac := tacGenImplAux suggestions

  let metaState ← goal.parentMetaState (← getRootMetaState)
  -- set postNorm := preNorm
  -- gref.modify λ g => g.setNormalizationState (.normal goal.preNormGoal metaState #[])
  gref.modify λ g => g.setNormalizationState (.normal goal.preNormGoal metaState (.ok #[]))

  let input : RuleTacInput := {
    goal := goal.preNormGoal
    mvars := goal.mvars
    indexMatchLocations := .empty
    patternInstantiations := .empty
    options := default
  }
  let excOrOutput ← runRuleTac tac ReplRuleName metaState input

  let result ← match excOrOutput with
  | Sum.inl exc => mkErrorResponse $ ← exc.toMessageData.toString
  | Sum.inr outp => do
    match ← addReplRapps gref (.unsafe ReplRule) outp.applications with
    | (.failed, _) => mkErrorResponse "failed rapp"
    | (.proved rrefs, clusters) | (.succeeded rrefs, clusters) => do
    let pps ← getTacticStatePps rrefs
    Response.mkSuccess clusters pps
  -- dbg_trace rootState
  if result.rootState == .proven then finalizeProof   -- loop will now call validateProof
  return result

@[implemented_by handleStepImpl]
opaque handleStep (req : Request) : TreeM Response

private def collectFVarsAux : Expr → NameSet
  | .fvar fvarId => NameSet.empty.insert fvarId.name
  | .app fm arg => (collectFVarsAux fm).union $ collectFVarsAux arg
  | .lam _ binderType body _ => (collectFVarsAux binderType).union $ collectFVarsAux body
  | .forallE _ binderType body _ => (collectFVarsAux binderType).union $ collectFVarsAux body
  | .letE _ type value body _ => ((collectFVarsAux type).union $ collectFVarsAux value).union $ collectFVarsAux body
  | .mdata _ expr => collectFVarsAux expr
  | .proj _ _ struct => collectFVarsAux struct
  | _ => NameSet.empty


private def collectFVars (e : Expr) : MetaM (Array Expr) := do
  let names := collectFVarsAux e
  let mut fvars := #[]
  for ldecl in ← getLCtx do
    if ldecl.isImplementationDetail then
      continue
    if names.contains ldecl.fvarId.name then
      fvars := fvars.push $ .fvar ldecl.fvarId
  return fvars


private def abstractAllLambdaFVars (e : Expr) : MetaM Expr := do
  let mut e' := e
  while e'.hasFVar do
    let fvars ← collectFVars e'
    if fvars.isEmpty then
      break
    e' ← Meta.mkLambdaFVars fvars e'
  return e'


def levels2Names : List Level → NameSet
  | [] => NameSet.empty
  | Level.param n :: us => (levels2Names us).insert n
  | _ :: us => levels2Names us

def collectFromLevel : Level → NameSet
| Level.zero => NameSet.empty
| Level.succ l => collectFromLevel l
| Level.param n => NameSet.empty.insert n
| Level.max l1 l2 => (collectFromLevel l1).union $ collectFromLevel l2
| Level.imax l1 l2 => (collectFromLevel l1).union $ collectFromLevel l2
| Level.mvar _ => NameSet.empty

def collectLevelParams : Expr → NameSet
  | .sort u => collectFromLevel u
  | .const _ us => levels2Names us
  | .app fm arg => (collectLevelParams fm).union $ collectLevelParams arg
  | .lam _ binderType body _ => (collectLevelParams binderType).union $ collectLevelParams body
  | .forallE _ binderType body _ => (collectLevelParams binderType).union $ collectLevelParams body
  | .letE _ type value body _ => ((collectLevelParams type).union $ collectLevelParams value).union $ collectLevelParams body
  | .mdata _ expr => collectLevelParams expr
  | .proj _ _ struct => collectLevelParams struct
  | _ => NameSet.empty

private def validateProof (tgt : Expr) (default : Response) : TreeM Response := do
  -- Kernel proof check. Returns `default` in case of success,
  -- otherwise an error message.

  let goal ← getRootMVarId

  -- let tgt ← getMainTarget >>= instantiateMVars
  let tgt_fmt ← Meta.ppExpr tgt
  -- let vs := collectFVarIds tgt  -- misses assumptions
  -- let fvars := vs.map Expr.fvar

  -- Check its assigned Expr from Aesop
  let some pf ← getProof? | throwError "[fatal] goal not assigned"
  let pf ← instantiateMVars pf
  let pft ← Meta.inferType pf >>= instantiateMVars
  let pft_fmt ← Meta.ppExpr pft

  if ! (← Meta.withTransparency .all (Meta.isExprDefEq tgt pft)) then
    return ← mkErrorResponse s!"proof type mismatch: {tgt_fmt} != {pft_fmt}"

  let pf ← goal.withContext $ abstractAllLambdaFVars pf
  let pft ← Meta.inferType pf >>= instantiateMVars

  if ← hasSorry pf then
    return ← mkErrorResponse s!"proof contains `sorry`: {pf} --- previously: {default.error}"

  if pf.hasExprMVar then
    return ← mkErrorResponse "proof contains metavariables"

  -- Kernel type check.
  let lvls := (collectLevelParams pf).toList
  let decl := Declaration.thmDecl {
      name := Name.anonymous, type := pft, value := pf
      levelParams := lvls
  }
  -- match (← getEnv).addDecl (← getOptions) decl with
  match (← getEnv).addDecl decl with
  | .ok    _  => return default
  | .error ex => return ← mkErrorResponse s!"kernel type check failed: {← MessageData.toString (ex.toMessageData (← getOptions))}"  -- decl: {pf} : {pft} -- types {tgt_fmt} VS. {pft_fmt}"


elab "tree_repl" : tactic => do
  Lean.Elab.Tactic.withMainContext do
    let goal ← Lean.Elab.Tactic.getMainGoal
    let goalDecl ← goal.getDecl
    let goalType := goalDecl.type
    _ ← TreeM.run' ⟨.none⟩ (← mkInitialTree goal)
      try
        printResponse $ ← Response.mkInitial
        loop goalType handleStep validateProof
        -- finalizeProof
        -- let some pf ← getProof? | throwError "could not reconstruct proof"
        -- let pf ← instantiateMVars pf
        -- let finalPf ← Meta.mkLambdaFVars fvars pf
        -- dbg_trace ← Lean.PrettyPrinter.ppExpr finalPf
        -- let decl := Declaration.thmDecl {
        --   name := Name.anonymous, type := finalType, value := finalPf
        --   levelParams := (collectLevelParams pf).toList
        -- }
        -- addDecl decl
        -- traceScript true
      finally freeTree
    return

-- theorem test (x : Nat) : x = x := by
--   tree_repl