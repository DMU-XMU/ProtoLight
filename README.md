# ProtoLight training workflow

First, we need to install SUMO and its python API. Requirements is not listed but you can find it by IDE hints.

If you want to run the code, you need to run the scripts as below after installing SUMO and its python API:

    python proto_pre_train_workflow.py


After the pre-training, the **proto-model** can be found in directory ckpt/proto_pre(the path is determined by the agent_id in proto_pre_train_workflow.py), you can rename the model as you like, and then change right path in proto_meta_train_workflow.py.

    meta_agent.load_model(eval_actor_path='last_model//proto_pre_actor_01.pkl', eval_critic_path='last_model//proto_pre_critic_01.pkl', eval_encoder_path='last_model//proto_pre_encoder_01.pkl', eval_proto_path='last_model//proto_pre_proto_01.pkl')

NOTING: now the path is invalid, this model is deprecated.

    python proto_meta_train_workflow.py

After the meta-training, the **meta-model** can be found in directory ckpt/proto_meta, you can rename the model as you like, and then change right path in proto_meta_test.py.

    agent.load_model(eval_actor_path='last_model//proto_meta_actor.pkl', eval_critic_path='last_model//proto_meta_critic.pkl',
    eval_encoder_path='last_model//proto_meta_encoder.pkl', eval_proto_path='last_model//proto_meta_proto.pkl')

Then, the meta-test can be run as below:

    python proto_meta_test.py

The result will be saved in directory ckpt. 

Finally, you can eval the model with the following code:

    python proto_eval.py

