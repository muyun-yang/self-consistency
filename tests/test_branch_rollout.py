"""Native Branch -> learned selection -> injected shared completion; no real GPU."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

from src.methods.controller_branch import branch_action, run_action
from src.methods.branch_rollout import build_selector_prompt
from tests.test_controller_branch import make_backend, make_state


def backend_for_selection(text='1'):
    backend=make_backend()
    backend.tokenizer.apply_chat_template.side_effect=lambda messages,**kw: '<user> '+messages[0]['content']+' </user> <assistant>'
    backend.tokenizer.encode.side_effect=lambda value,**kw: [8] if value=='</think>' else [100+i for i,_ in enumerate(value.split())]
    backend.tokenizer.decode.side_effect=lambda ids,**kw: text if ids==[91] else 'reused context'
    def sample(state,*,num_samples,max_new_tokens,seed):
        if state.enable_thinking:
            tokens=([[5,9],[6,7,9]] + [[20+i,9] for i in range(2,num_samples)])[:num_samples]
            texts=[f'candidate {i}' for i in range(num_samples)]
            return {'responses':texts,'raw_responses':texts,
                'generated_tokens':[len(t) for t in tokens],'generated_token_ids':tokens,
                'response_token_ids':[list(state.prefix_token_ids)+t for t in tokens],
                'finish_reasons':['eos']*num_samples,'has_thinking_end':[True]*num_samples,
                'latency':0.1,'input_tokens':len(state.prompt_token_ids)+len(state.prefix_token_ids)}
        return {'responses':[text],'raw_responses':[text],'generated_tokens':[1],
            'generated_token_ids':[[91]],'response_token_ids':[[91]],'finish_reasons':['eos'],
            'has_thinking_end':[False],'latency':0.2,'input_tokens':len(state.prompt_token_ids)}
    backend.continue_from_state.side_effect=sample
    return backend


def state_for_rollout():
    state=make_state();state.update(total_budget=4096,spent_tokens=512)
    return state


def final_policy(state,backend,*,max_new_tokens,seed):
    assert max_new_tokens==state['remaining_tokens']==state['total_budget']-state['spent_tokens']
    return {'state_id':state['state_id'],'status':'ok','done':True,'final_answer':'policy final answer',
        'finish_reason':'natural_answer','delta_generated_tokens':2,'delta_inserted_tokens':1,
        'delta_charged_tokens':3,'total_charged_tokens':state['spent_tokens']+3,
        'traces':[{'from':'injected common policy'}],'latency_sec':0.3}


class BranchRolloutTests(TestCase):
    def test_select_then_call_same_model_policy_with_exact_chosen_context(self):
        state=state_for_rollout();original=deepcopy(state);backend=backend_for_selection()
        policy=Mock(side_effect=final_policy)
        with patch('src.methods.branch.run_branch',side_effect=AssertionError('old vote-only step used')):
            out=branch_action(state,backend,shared_policy=policy,action_budget=512)
        self.assertEqual(state,original)
        self.assertEqual(out['final_answer'],'policy final answer')
        self.assertEqual(out['state_id'],state['state_id'])
        self.assertEqual(out['selected_branch_index'],1)
        passed,same_backend=policy.call_args.args
        self.assertIs(same_backend,backend)
        self.assertEqual(passed['prompt_ids'],[1,2])
        self.assertEqual(passed['prefix_ids'],[3,4,6,7,9])
        self.assertEqual(passed['source_state_id'],'s001')
        self.assertNotIn('gold_answer',passed)
        self.assertEqual(passed['finish_reason'],'eos')
        self.assertTrue(passed['has_thinking_end'])
        self.assertEqual(policy.call_args.kwargs['seed'],45)
        selector=out['traces'][2]
        self.assertEqual(selector['phase'],'selector')
        self.assertGreater(selector['delta_inserted_tokens'],0)
        self.assertEqual(passed['spent_tokens'],512+5+1+selector['delta_inserted_tokens'])
        self.assertEqual(out['delta_charged_tokens'],out['action_stage_charged_tokens']+3)
        self.assertEqual(out['delta_charged_tokens'],sum(t['delta_charged_tokens'] for t in out['traces']))
        self.assertEqual(out['total_charged_tokens'],512+out['delta_charged_tokens'])
        self.assertLessEqual(out['action_stage_charged_tokens'],512)
        self.assertEqual([c.kwargs['seed'] for c in backend.continue_from_state.call_args_list],[43,44])
        # EOS savings go to the common policy; no action stage forced fill.
        branch_limit=backend.continue_from_state.call_args_list[0].kwargs['max_new_tokens']
        self.assertGreater(branch_limit,3)
        self.assertEqual(out['action_stage_generated_tokens'],6)
        self.assertEqual(out['shared_policy_budget'],4096-passed['spent_tokens'])

    def test_invalid_choice_falls_back_to_original_prefix_and_keeps_all_costs(self):
        backend=backend_for_selection('99');policy=Mock(side_effect=final_policy)
        out=branch_action(state_for_rollout(),backend,shared_policy=policy,action_budget=512)
        self.assertIsNone(out['selected_branch_index'])
        self.assertEqual(out['action_stage_reason'],'invalid_selection_use_original_prefix')
        self.assertEqual(policy.call_args.args[0]['prefix_ids'],[3,4])
        self.assertGreater(policy.call_args.args[0]['spent_tokens'],512+5)
        self.assertTrue(out['done'])

    def test_too_small_selector_budget_skips_native_stage_but_finishes(self):
        backend=backend_for_selection();policy=Mock(side_effect=final_policy)
        out=branch_action(state_for_rollout(),backend,shared_policy=policy,action_budget=512,selector_budget=1)
        backend.continue_from_state.assert_not_called()
        self.assertEqual(out['action_stage_charged_tokens'],0)
        self.assertEqual(policy.call_args.kwargs['max_new_tokens'],3584)
        self.assertEqual(out['finish_reason'],'natural_answer')

    def test_small_global_remainder_is_forwarded_without_native_stage(self):
        state=state_for_rollout();state['total_budget']=516
        backend=backend_for_selection();policy=Mock(side_effect=final_policy)
        out=branch_action(state,backend,shared_policy=policy,action_budget=512)
        backend.continue_from_state.assert_not_called()
        self.assertEqual(policy.call_args.kwargs['max_new_tokens'],4)
        self.assertEqual(out['total_charged_tokens'],515)

    def test_policy_cannot_hide_cost_or_return_unfinished_success(self):
        for change in ({'total_charged_tokens':0},{'delta_charged_tokens':9999},{'done':False}):
            with self.subTest(change=change):
                def bad(state,backend,**kwargs):return {**final_policy(state,backend,**kwargs),**change}
                with self.assertRaises(ValueError):
                    branch_action(state_for_rollout(),backend_for_selection(),shared_policy=bad,action_budget=512)

    def test_policy_mutation_does_not_change_the_validated_budget_or_source(self):
        state=state_for_rollout();original=deepcopy(state)
        def mutate(handoff,backend,**kwargs):
            result=final_policy(handoff,backend,**kwargs)
            handoff['spent_tokens']=0;handoff['prefix_ids'].append(999)
            return result
        out=branch_action(state,backend_for_selection(),shared_policy=mutate,action_budget=512)
        self.assertEqual(state,original)
        self.assertEqual(out['total_charged_tokens'],512+out['delta_charged_tokens'])
        self.assertNotIn('state',out['traces'][-1])

    def test_exhausted_budget_never_generates_or_calls_policy(self):
        state=state_for_rollout();state['spent_tokens']=4096
        backend=backend_for_selection();policy=Mock(side_effect=final_policy)
        out=branch_action(state,backend,shared_policy=policy,action_budget=512)
        self.assertEqual(out['status'],'infeasible');self.assertTrue(out['done'])
        policy.assert_not_called();backend.continue_from_state.assert_not_called()

    def test_more_than_two_branches_and_selector_index(self):
        policy=Mock(side_effect=final_policy)
        out=branch_action(state_for_rollout(),backend_for_selection('2'),shared_policy=policy,
                          action_budget=512,num_branches=3)
        self.assertEqual(out['selected_branch_index'],2)
        self.assertEqual(policy.call_args.args[0]['prefix_ids'],[3,4,22,9])
        self.assertEqual(len([t for t in out['traces'] if t['phase']=='branch']),3)
        self.assertEqual(out['action_stage_generated_tokens'],8)

    def test_self_consistent_policy_cost_still_cannot_exceed_remaining_budget(self):
        def overflow(handoff,backend,**kwargs):
            result=final_policy(handoff,backend,**kwargs)
            cost=handoff['remaining_tokens']+1
            result.update(delta_generated_tokens=cost,delta_inserted_tokens=0,
                          delta_charged_tokens=cost,total_charged_tokens=handoff['spent_tokens']+cost)
            return result
        with self.assertRaisesRegex(ValueError,'exceeds remaining budget'):
            branch_action(state_for_rollout(),backend_for_selection(),shared_policy=overflow,action_budget=512)

    def test_public_outcome_excludes_reasoning_and_arbitrary_callback_fields(self):
        import json
        marker='PRIVATE_REASONING_MARKER'
        backend=backend_for_selection(marker)
        policy=Mock()
        def verbose(handoff,base,**kwargs):
            final=final_policy(handoff,base,**kwargs)
            final.update(final_text=marker,raw_response=marker,
                         generated_ids=[123456789],state=handoff,
                         extra={'nested':{'reasoning':marker}},
                         traces=[{'phase':'finisher','raw_response':marker,
                                  'generated_ids':[123456789],'state':handoff}])
            return final
        policy.side_effect=verbose
        out=branch_action(state_for_rollout(),backend,shared_policy=policy,action_budget=512)
        self.assertEqual(out['final_answer'],'policy final answer')
        self.assertNotIn(marker,json.dumps(out))
        self.assertNotIn('123456789',json.dumps(out))
        allowed={'phase','branch_index','finish_reason','has_thinking_end',
                 'max_new_tokens','seed','selected_branch_index','status','done',
                 'delta_generated_tokens','delta_inserted_tokens','delta_charged_tokens'}
        for trace in out['traces']:
            self.assertLessEqual(set(trace),allowed)
        for field in ('final_text','raw_response','generated_ids','state','extra'):
            self.assertNotIn(field,out)
        # The selected fallback context is still provided internally.
        self.assertEqual(policy.call_args.args[0]['prefix_ids'],[3,4])
        self.assertEqual(out['delta_charged_tokens'],sum(t['delta_charged_tokens'] for t in out['traces']))

    def test_selector_prompt_still_accounts_for_inserted_controls_internally(self):
        from src.methods.controller_branch import _internal_state
        backend=backend_for_selection()
        source=_internal_state(state_for_rollout(),backend,seed=43,temperature=0.6,top_p=0.95,top_k=20)
        prompt=build_selector_prompt(source,backend,[[5,9],[6,7,9]])
        self.assertEqual(len(prompt['inserted_ids']),sum(
            len(part['token_ids']) for part in prompt['parts'] if part['kind']=='control'))
        self.assertEqual(prompt['input_ids'],[t for part in prompt['parts'] for t in part['token_ids']])

    def test_shared_policy_is_required(self):
        with self.assertRaises(TypeError):
            branch_action(state_for_rollout(),backend_for_selection(),action_budget=512)


class TeamAdapterTests(TestCase):
    def test_protocol_adapter_and_zero_cost_completed_policy(self):
        state=state_for_rollout();backend=backend_for_selection();protocol={'delta':512,'num_branches':2}
        original=deepcopy(protocol)
        def accept(handoff,base,**kwargs):
            self.assertEqual(handoff['finish_reason'],'eos')
            result=final_policy(handoff,base,**kwargs)
            result.update(final_answer='accepted by shared policy',delta_generated_tokens=0,
                          delta_inserted_tokens=0,delta_charged_tokens=0,
                          total_charged_tokens=handoff['spent_tokens'])
            return result
        out=run_action(backend,state,protocol=protocol,shared_policy=accept,seed=43)
        self.assertEqual(out['final_answer'],'accepted by shared policy')
        self.assertTrue(out['shared_policy_called'])
        self.assertEqual(out['delta_charged_tokens'],out['action_stage_charged_tokens'])
        self.assertEqual(protocol,original)

    def test_other_actions_and_missing_delta_are_rejected(self):
        for action,protocol in [('continue',{'delta':512}),('branch',{})]:
            with self.assertRaises(ValueError):
                run_action(backend_for_selection(),state_for_rollout(),action=action,
                           protocol=protocol,shared_policy=final_policy)
