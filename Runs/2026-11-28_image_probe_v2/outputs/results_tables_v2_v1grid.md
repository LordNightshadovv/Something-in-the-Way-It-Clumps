**Primary background variant: `allsub`** (`primary_variant` of `configs/rerun_config.json`); comparison variants: `v1`, `nosub`.  Rows are marked `primary` / `comparison` in the `role` column; within a configuration the primary variant is listed first; differences are oriented primary minus comparison variant.

### Sample A, buffer 0 arcmin, task presence (validation clumps 2,728; training 10,815)

| configuration | role | mode | features | penalty | log_loss [95% CI, cluster bootstrap] | iid CI | tile CI | block CI |
|---|---|---|---:|---:|---|---|---|---|
| constant | - | - | - | - | 0.5107 [0.4904, 0.5310] | [0.4907, 0.5312] | [0.4834, 0.5476] | [0.4774, 0.5448] |
| convnext_tiny field [allsub, gray, ln=none, area=logN] | primary | - | 3841 | 1 | 0.4467 [0.4273, 0.4669] | [0.4284, 0.4658] | [0.4258, 0.4788] | [0.4161, 0.4753] |
| convnext_tiny field [v1, gray, ln=none, area=logN] | comparison | - | 3841 | 0.316 | 0.4438 [0.4234, 0.4643] | [0.4244, 0.4641] | [0.4214, 0.4761] | [0.4132, 0.4718] |
| convnext_tiny field [nosub, gray, ln=none, area=logN] | comparison | - | 3841 | 0.316 | 0.4432 [0.4222, 0.4640] | [0.4239, 0.4633] | [0.4227, 0.4746] | [0.4125, 0.4726] |
| convnext_tiny field [allsub, gray, ln=none, area=logN_free] | primary | - | 3841 | 1 | 0.4446 [0.4254, 0.4646] | [0.4269, 0.4635] | [0.4242, 0.4759] | [0.4142, 0.4727] |
| convnext_tiny field [v1, gray, ln=none, area=logN_free] | comparison | - | 3841 | 0.316 | 0.4420 [0.4216, 0.4627] | [0.4229, 0.4625] | [0.4202, 0.4741] | [0.4119, 0.4696] |
| convnext_tiny field [nosub, gray, ln=none, area=logN_free] | comparison | - | 3841 | 0.316 | 0.4418 [0.4206, 0.4620] | [0.4222, 0.4619] | [0.4217, 0.4727] | [0.4117, 0.4710] |
| convnext_tiny field [allsub, gray, ln=none, area=none] | primary | - | 3840 | 1 | 0.4470 [0.4276, 0.4671] | [0.4286, 0.4661] | [0.4260, 0.4792] | [0.4163, 0.4756] |
| convnext_tiny field [v1, gray, ln=none, area=none] | comparison | - | 3840 | 0.316 | 0.4447 [0.4243, 0.4656] | [0.4251, 0.4652] | [0.4222, 0.4771] | [0.4141, 0.4728] |
| convnext_tiny field [nosub, gray, ln=none, area=none] | comparison | - | 3840 | 0.316 | 0.4440 [0.4229, 0.4650] | [0.4246, 0.4639] | [0.4233, 0.4756] | [0.4130, 0.4735] |
| convnext_tiny field+target [allsub, gray, ln=none, area=logN] | primary | - | 7681 | 1 | 0.4385 [0.4195, 0.4594] | [0.4194, 0.4585] | [0.4158, 0.4733] | [0.4068, 0.4685] |
| convnext_tiny field+target [v1, gray, ln=none, area=logN] | comparison | - | 7681 | 1 | 0.4368 [0.4164, 0.4566] | [0.4177, 0.4565] | [0.4147, 0.4706] | [0.4057, 0.4654] |
| convnext_tiny field+target [nosub, gray, ln=none, area=logN] | comparison | - | 7681 | 1 | 0.4398 [0.4195, 0.4601] | [0.4201, 0.4592] | [0.4180, 0.4731] | [0.4095, 0.4696] |
| convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | primary | - | 7681 | 1 | 0.4368 [0.4179, 0.4576] | [0.4183, 0.4567] | [0.4147, 0.4707] | [0.4054, 0.4664] |
| convnext_tiny field+target [v1, gray, ln=none, area=logN_free] | comparison | - | 7681 | 1 | 0.4352 [0.4151, 0.4551] | [0.4162, 0.4547] | [0.4136, 0.4685] | [0.4043, 0.4635] |
| convnext_tiny field+target [nosub, gray, ln=none, area=logN_free] | comparison | - | 7681 | 1 | 0.4386 [0.4184, 0.4587] | [0.4189, 0.4589] | [0.4176, 0.4708] | [0.4086, 0.4685] |
| convnext_tiny field+target [allsub, gray, ln=none, area=none] | primary | - | 7680 | 1 | 0.4386 [0.4196, 0.4594] | [0.4195, 0.4586] | [0.4159, 0.4734] | [0.4069, 0.4686] |
| convnext_tiny field+target [v1, gray, ln=none, area=none] | comparison | - | 7680 | 1 | 0.4369 [0.4165, 0.4568] | [0.4177, 0.4566] | [0.4148, 0.4708] | [0.4058, 0.4655] |
| convnext_tiny field+target [nosub, gray, ln=none, area=none] | comparison | - | 7680 | 1 | 0.4399 [0.4196, 0.4601] | [0.4203, 0.4593] | [0.4181, 0.4733] | [0.4096, 0.4697] |
| resnet18 field [allsub, gray, ln=none, area=logN] | primary | - | 2561 | 1 | 0.4537 [0.4346, 0.4726] | [0.4360, 0.4719] | [0.4266, 0.4884] | [0.4223, 0.4835] |
| resnet18 field [v1, gray, ln=none, area=logN] | comparison | - | 2561 | 0.316 | 0.4498 [0.4290, 0.4700] | [0.4311, 0.4691] | [0.4301, 0.4800] | [0.4178, 0.4788] |
| resnet18 field [nosub, gray, ln=none, area=logN] | comparison | - | 2561 | 0.316 | 0.4473 [0.4271, 0.4665] | [0.4281, 0.4661] | [0.4304, 0.4732] | [0.4157, 0.4775] |
| resnet18 field [allsub, gray, ln=none, area=logN_free] | primary | - | 2561 | 0.316 | 0.4528 [0.4330, 0.4736] | [0.4335, 0.4723] | [0.4264, 0.4885] | [0.4199, 0.4833] |
| resnet18 field [v1, gray, ln=none, area=logN_free] | comparison | - | 2561 | 0.316 | 0.4488 [0.4277, 0.4690] | [0.4302, 0.4684] | [0.4293, 0.4788] | [0.4173, 0.4776] |
| resnet18 field [nosub, gray, ln=none, area=logN_free] | comparison | - | 2561 | 0.316 | 0.4461 [0.4260, 0.4650] | [0.4268, 0.4649] | [0.4295, 0.4716] | [0.4147, 0.4762] |
| resnet18 field [allsub, gray, ln=none, area=none] | primary | - | 2560 | 1 | 0.4538 [0.4347, 0.4727] | [0.4361, 0.4720] | [0.4267, 0.4885] | [0.4224, 0.4836] |
| resnet18 field [v1, gray, ln=none, area=none] | comparison | - | 2560 | 0.316 | 0.4502 [0.4295, 0.4705] | [0.4315, 0.4695] | [0.4305, 0.4805] | [0.4182, 0.4793] |
| resnet18 field [nosub, gray, ln=none, area=none] | comparison | - | 2560 | 0.316 | 0.4478 [0.4277, 0.4673] | [0.4286, 0.4666] | [0.4308, 0.4738] | [0.4159, 0.4779] |
| resnet18 field+target [allsub, gray, ln=none, area=logN] | primary | - | 5121 | 1 | 0.4473 [0.4280, 0.4665] | [0.4295, 0.4664] | [0.4182, 0.4847] | [0.4152, 0.4775] |
| resnet18 field+target [v1, gray, ln=none, area=logN] | comparison | - | 5121 | 1 | 0.4445 [0.4246, 0.4629] | [0.4265, 0.4637] | [0.4227, 0.4769] | [0.4138, 0.4741] |
| resnet18 field+target [nosub, gray, ln=none, area=logN] | comparison | - | 5121 | 1 | 0.4445 [0.4247, 0.4628] | [0.4255, 0.4633] | [0.4266, 0.4719] | [0.4125, 0.4754] |
| resnet18 field+target [allsub, gray, ln=none, area=logN_free] | primary | - | 5121 | 1 | 0.4454 [0.4262, 0.4644] | [0.4275, 0.4645] | [0.4168, 0.4820] | [0.4137, 0.4751] |
| resnet18 field+target [v1, gray, ln=none, area=logN_free] | comparison | - | 5121 | 1 | 0.4426 [0.4226, 0.4610] | [0.4243, 0.4617] | [0.4213, 0.4743] | [0.4122, 0.4715] |
| resnet18 field+target [nosub, gray, ln=none, area=logN_free] | comparison | - | 5121 | 1 | 0.4429 [0.4229, 0.4612] | [0.4239, 0.4616] | [0.4256, 0.4694] | [0.4120, 0.4734] |
| resnet18 field+target [allsub, gray, ln=none, area=none] | primary | - | 5120 | 1 | 0.4476 [0.4282, 0.4668] | [0.4298, 0.4665] | [0.4184, 0.4850] | [0.4155, 0.4779] |
| resnet18 field+target [v1, gray, ln=none, area=none] | comparison | - | 5120 | 1 | 0.4447 [0.4248, 0.4632] | [0.4267, 0.4639] | [0.4229, 0.4772] | [0.4140, 0.4744] |
| resnet18 field+target [nosub, gray, ln=none, area=none] | comparison | - | 5120 | 1 | 0.4446 [0.4248, 0.4630] | [0.4256, 0.4633] | [0.4267, 0.4720] | [0.4126, 0.4756] |
| area only (log N_ellipse) + logN | - | - | 1 | 0.316 | 0.5103 [0.4901, 0.5305] | [0.4906, 0.5311] | [0.4827, 0.5471] | [0.4769, 0.5443] |
| area only (log N_ellipse) + logN_free | - | - | 1 | 100* | 0.5108 [0.4911, 0.5312] | [0.4912, 0.5317] | [0.4826, 0.5477] | [0.4768, 0.5450] |
| brightness-only (ellipse + field) [allsub] | primary | - | 20 | 0.00316 | 0.4648 [0.4459, 0.4843] | [0.4455, 0.4840] | [0.4429, 0.4984] | [0.4338, 0.4926] |
| brightness-only (ellipse + field) [v1] | comparison | - | 20 | 0.0001* | 0.4353 [0.4135, 0.4574] | [0.4152, 0.4558] | [0.4139, 0.4681] | [0.4027, 0.4637] |
| brightness-only (ellipse + field) [nosub] | comparison | - | 20 | 0.0001* | 0.4400 [0.4172, 0.4625] | [0.4190, 0.4614] | [0.4181, 0.4734] | [0.4065, 0.4692] |
| brightness-only (field only, ellipse-free) [allsub] + logN | primary | - | 11 | 0.0001* | 0.4790 [0.4608, 0.4976] | [0.4615, 0.4969] | [0.4563, 0.5139] | [0.4474, 0.5091] |
| brightness-only (field only, ellipse-free) [v1] + logN | comparison | - | 11 | 0.0001* | 0.4553 [0.4333, 0.4777] | [0.4346, 0.4758] | [0.4326, 0.4899] | [0.4232, 0.4845] |
| brightness-only (field only, ellipse-free) [nosub] + logN | comparison | - | 11 | 0.0001* | 0.4578 [0.4350, 0.4804] | [0.4371, 0.4789] | [0.4351, 0.4926] | [0.4247, 0.4875] |
| brightness-only (field only, ellipse-free) [allsub] + logN_free | primary | - | 11 | 0.0001* | 0.4790 [0.4607, 0.4975] | [0.4614, 0.4969] | [0.4563, 0.5139] | [0.4473, 0.5091] |
| brightness-only (field only, ellipse-free) [v1] + logN_free | comparison | - | 11 | 0.0001* | 0.4552 [0.4331, 0.4776] | [0.4345, 0.4758] | [0.4326, 0.4898] | [0.4231, 0.4844] |
| brightness-only (field only, ellipse-free) [nosub] + logN_free | comparison | - | 11 | 0.0001* | 0.4578 [0.4349, 0.4804] | [0.4371, 0.4789] | [0.4351, 0.4925] | [0.4247, 0.4874] |
| brightness-only (field only, ellipse-free) [allsub] | primary | - | 10 | 0.0001* | 0.4785 [0.4608, 0.4968] | [0.4612, 0.4963] | [0.4561, 0.5128] | [0.4466, 0.5083] |
| brightness-only (field only, ellipse-free) [v1] | comparison | - | 10 | 0.0001* | 0.4548 [0.4328, 0.4775] | [0.4345, 0.4752] | [0.4323, 0.4894] | [0.4225, 0.4841] |
| brightness-only (field only, ellipse-free) [nosub] | comparison | - | 10 | 0.0001* | 0.4571 [0.4341, 0.4800] | [0.4365, 0.4782] | [0.4345, 0.4918] | [0.4240, 0.4866] |

### Sample A, buffer 0 arcmin, task binary_class (validation clumps 561; training 2,286)

| configuration | role | mode | features | penalty | log_loss [95% CI, cluster bootstrap] | iid CI | tile CI | block CI |
|---|---|---|---:|---:|---|---|---|---|
| constant | - | - | - | - | 0.6662 [0.6528, 0.6796] | [0.6536, 0.6788] | [0.6533, 0.6771] | [0.6519, 0.6830] |
| convnext_tiny field [allsub, gray, ln=none, area=logN] | primary | - | 3841 | 3.16 | 0.5711 [0.5393, 0.6041] | [0.5381, 0.6028] | [0.5190, 0.6016] | [0.5426, 0.6072] |
| convnext_tiny field [v1, gray, ln=none, area=logN] | comparison | - | 3841 | 1 | 0.5615 [0.5266, 0.5975] | [0.5261, 0.5950] | [0.4971, 0.5993] | [0.5286, 0.6002] |
| convnext_tiny field [nosub, gray, ln=none, area=logN] | comparison | - | 3841 | 1 | 0.5591 [0.5242, 0.5961] | [0.5235, 0.5920] | [0.4919, 0.5935] | [0.5238, 0.6008] |
| convnext_tiny field [allsub, gray, ln=none, area=logN_free] | primary | - | 3841 | 3.16 | 0.5706 [0.5379, 0.6035] | [0.5348, 0.6053] | [0.5125, 0.6122] | [0.5409, 0.6077] |
| convnext_tiny field [v1, gray, ln=none, area=logN_free] | comparison | - | 3841 | 1 | 0.5623 [0.5278, 0.5994] | [0.5271, 0.5990] | [0.4933, 0.6077] | [0.5277, 0.6031] |
| convnext_tiny field [nosub, gray, ln=none, area=logN_free] | comparison | - | 3841 | 1 | 0.5591 [0.5226, 0.5981] | [0.5236, 0.5941] | [0.4893, 0.5995] | [0.5244, 0.6003] |
| convnext_tiny field [allsub, gray, ln=none, area=none] | primary | - | 3840 | 3.16 | 0.5715 [0.5391, 0.6047] | [0.5385, 0.6033] | [0.5196, 0.6016] | [0.5427, 0.6077] |
| convnext_tiny field [v1, gray, ln=none, area=none] | comparison | - | 3840 | 1 | 0.5621 [0.5270, 0.5986] | [0.5268, 0.5955] | [0.4981, 0.5991] | [0.5297, 0.6006] |
| convnext_tiny field [nosub, gray, ln=none, area=none] | comparison | - | 3840 | 1 | 0.5598 [0.5246, 0.5968] | [0.5241, 0.5924] | [0.4928, 0.5941] | [0.5244, 0.6017] |
| convnext_tiny field+target [allsub, gray, ln=none, area=logN] | primary | - | 7681 | 3.16 | 0.5623 [0.5242, 0.5987] | [0.5254, 0.5975] | [0.5117, 0.5962] | [0.5276, 0.6051] |
| convnext_tiny field+target [v1, gray, ln=none, area=logN] | comparison | - | 7681 | 1 | 0.5515 [0.5118, 0.5927] | [0.5127, 0.5899] | [0.4939, 0.5871] | [0.5159, 0.5948] |
| convnext_tiny field+target [nosub, gray, ln=none, area=logN] | comparison | - | 7681 | 1 | 0.5500 [0.5125, 0.5921] | [0.5131, 0.5876] | [0.4957, 0.5820] | [0.5135, 0.5918] |
| convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | primary | - | 7681 | 3.16 | 0.5633 [0.5261, 0.6013] | [0.5256, 0.6000] | [0.5082, 0.6039] | [0.5292, 0.6051] |
| convnext_tiny field+target [v1, gray, ln=none, area=logN_free] | comparison | - | 7681 | 1 | 0.5529 [0.5139, 0.5937] | [0.5130, 0.5928] | [0.4917, 0.5936] | [0.5166, 0.5973] |
| convnext_tiny field+target [nosub, gray, ln=none, area=logN_free] | comparison | - | 7681 | 1 | 0.5519 [0.5134, 0.5945] | [0.5150, 0.5910] | [0.4953, 0.5875] | [0.5154, 0.5933] |
| convnext_tiny field+target [allsub, gray, ln=none, area=none] | primary | - | 7680 | 3.16 | 0.5624 [0.5243, 0.5987] | [0.5255, 0.5977] | [0.5119, 0.5962] | [0.5276, 0.6052] |
| convnext_tiny field+target [v1, gray, ln=none, area=none] | comparison | - | 7680 | 1 | 0.5515 [0.5118, 0.5927] | [0.5128, 0.5897] | [0.4940, 0.5869] | [0.5157, 0.5947] |
| convnext_tiny field+target [nosub, gray, ln=none, area=none] | comparison | - | 7680 | 1 | 0.5500 [0.5125, 0.5920] | [0.5131, 0.5875] | [0.4958, 0.5817] | [0.5135, 0.5918] |
| resnet18 field [allsub, gray, ln=none, area=logN] | primary | - | 2561 | 1 | 0.5817 [0.5491, 0.6173] | [0.5484, 0.6150] | [0.5135, 0.6249] | [0.5493, 0.6208] |
| resnet18 field [v1, gray, ln=none, area=logN] | comparison | - | 2561 | 1 | 0.5698 [0.5392, 0.6021] | [0.5398, 0.6016] | [0.5023, 0.6047] | [0.5416, 0.6023] |
| resnet18 field [nosub, gray, ln=none, area=logN] | comparison | - | 2561 | 1 | 0.5652 [0.5298, 0.6000] | [0.5320, 0.5998] | [0.4981, 0.6033] | [0.5322, 0.6033] |
| resnet18 field [allsub, gray, ln=none, area=logN_free] | primary | - | 2561 | 3.16 | 0.5770 [0.5444, 0.6087] | [0.5460, 0.6091] | [0.5169, 0.6257] | [0.5465, 0.6135] |
| resnet18 field [v1, gray, ln=none, area=logN_free] | comparison | - | 2561 | 1 | 0.5703 [0.5359, 0.6052] | [0.5371, 0.6045] | [0.4985, 0.6170] | [0.5391, 0.6045] |
| resnet18 field [nosub, gray, ln=none, area=logN_free] | comparison | - | 2561 | 1 | 0.5651 [0.5272, 0.6008] | [0.5305, 0.6037] | [0.4973, 0.5998] | [0.5335, 0.6043] |
| resnet18 field [allsub, gray, ln=none, area=none] | primary | - | 2560 | 3.16 | 0.5832 [0.5524, 0.6123] | [0.5554, 0.6120] | [0.5239, 0.6201] | [0.5541, 0.6180] |
| resnet18 field [v1, gray, ln=none, area=none] | comparison | - | 2560 | 1 | 0.5711 [0.5402, 0.6029] | [0.5409, 0.6022] | [0.5041, 0.6054] | [0.5428, 0.6036] |
| resnet18 field [nosub, gray, ln=none, area=none] | comparison | - | 2560 | 1 | 0.5666 [0.5310, 0.6019] | [0.5335, 0.6008] | [0.4995, 0.6066] | [0.5339, 0.6048] |
| resnet18 field+target [allsub, gray, ln=none, area=logN] | primary | - | 5121 | 3.16 | 0.5739 [0.5420, 0.6072] | [0.5431, 0.6051] | [0.5104, 0.6088] | [0.5442, 0.6111] |
| resnet18 field+target [v1, gray, ln=none, area=logN] | comparison | - | 5121 | 1 | 0.5644 [0.5284, 0.6012] | [0.5285, 0.6023] | [0.4951, 0.5999] | [0.5305, 0.6053] |
| resnet18 field+target [nosub, gray, ln=none, area=logN] | comparison | - | 5121 | 1 | 0.5601 [0.5210, 0.5977] | [0.5209, 0.5973] | [0.4960, 0.5933] | [0.5235, 0.6021] |
| resnet18 field+target [allsub, gray, ln=none, area=logN_free] | primary | - | 5121 | 3.16 | 0.5749 [0.5404, 0.6107] | [0.5403, 0.6093] | [0.5087, 0.6198] | [0.5435, 0.6124] |
| resnet18 field+target [v1, gray, ln=none, area=logN_free] | comparison | - | 5121 | 1 | 0.5665 [0.5295, 0.6057] | [0.5289, 0.6059] | [0.4934, 0.6106] | [0.5318, 0.6091] |
| resnet18 field+target [nosub, gray, ln=none, area=logN_free] | comparison | - | 5121 | 1 | 0.5620 [0.5216, 0.6018] | [0.5225, 0.6032] | [0.4980, 0.5948] | [0.5260, 0.6041] |
| resnet18 field+target [allsub, gray, ln=none, area=none] | primary | - | 5120 | 3.16 | 0.5743 [0.5421, 0.6075] | [0.5435, 0.6056] | [0.5108, 0.6088] | [0.5446, 0.6114] |
| resnet18 field+target [v1, gray, ln=none, area=none] | comparison | - | 5120 | 1 | 0.5645 [0.5285, 0.6013] | [0.5287, 0.6023] | [0.4955, 0.5999] | [0.5309, 0.6050] |
| resnet18 field+target [nosub, gray, ln=none, area=none] | comparison | - | 5120 | 1 | 0.5602 [0.5211, 0.5978] | [0.5210, 0.5974] | [0.4961, 0.5942] | [0.5236, 0.6018] |
| area only (log N_ellipse) + logN | - | - | 1 | 0.0316 | 0.6420 [0.6221, 0.6628] | [0.6226, 0.6637] | [0.6233, 0.6675] | [0.6225, 0.6627] |
| area only (log N_ellipse) + logN_free | - | - | 1 | 100* | 0.6424 [0.6208, 0.6646] | [0.6214, 0.6655] | [0.6228, 0.6698] | [0.6216, 0.6643] |
| brightness-only (ellipse + field) [allsub] | primary | - | 20 | 0.00316 | 0.5724 [0.5405, 0.6052] | [0.5394, 0.6077] | [0.5059, 0.6134] | [0.5376, 0.6113] |
| brightness-only (ellipse + field) [v1] | comparison | - | 20 | 0.001 | 0.5678 [0.5322, 0.6049] | [0.5332, 0.6053] | [0.4983, 0.6134] | [0.5325, 0.6085] |
| brightness-only (ellipse + field) [nosub] | comparison | - | 20 | 0.001 | 0.5733 [0.5370, 0.6105] | [0.5380, 0.6116] | [0.5026, 0.6257] | [0.5414, 0.6099] |
| brightness-only (field only, ellipse-free) [allsub] + logN | primary | - | 11 | 0.0001* | 0.5886 [0.5569, 0.6208] | [0.5564, 0.6213] | [0.5209, 0.6322] | [0.5550, 0.6233] |
| brightness-only (field only, ellipse-free) [v1] + logN | comparison | - | 11 | 0.0001* | 0.5758 [0.5399, 0.6104] | [0.5416, 0.6128] | [0.5057, 0.6232] | [0.5419, 0.6120] |
| brightness-only (field only, ellipse-free) [nosub] + logN | comparison | - | 11 | 0.000316 | 0.5823 [0.5475, 0.6164] | [0.5492, 0.6201] | [0.5154, 0.6305] | [0.5498, 0.6180] |
| brightness-only (field only, ellipse-free) [allsub] + logN_free | primary | - | 11 | 0.0001* | 0.5886 [0.5569, 0.6208] | [0.5564, 0.6213] | [0.5209, 0.6323] | [0.5550, 0.6234] |
| brightness-only (field only, ellipse-free) [v1] + logN_free | comparison | - | 11 | 0.0001* | 0.5758 [0.5398, 0.6104] | [0.5415, 0.6129] | [0.5055, 0.6233] | [0.5419, 0.6121] |
| brightness-only (field only, ellipse-free) [nosub] + logN_free | comparison | - | 11 | 0.0001* | 0.5823 [0.5472, 0.6171] | [0.5490, 0.6203] | [0.5140, 0.6310] | [0.5499, 0.6187] |
| brightness-only (field only, ellipse-free) [allsub] | primary | - | 10 | 0.0001* | 0.6052 [0.5757, 0.6356] | [0.5754, 0.6346] | [0.5423, 0.6375] | [0.5731, 0.6393] |
| brightness-only (field only, ellipse-free) [v1] | comparison | - | 10 | 0.0001* | 0.5933 [0.5604, 0.6255] | [0.5620, 0.6242] | [0.5240, 0.6289] | [0.5611, 0.6281] |
| brightness-only (field only, ellipse-free) [nosub] | comparison | - | 10 | 0.0001* | 0.5981 [0.5675, 0.6295] | [0.5692, 0.6287] | [0.5310, 0.6376] | [0.5665, 0.6319] |

### Sample A, buffer 0 arcmin, task mean_class (validation clumps 561; training 2,286)

| configuration | role | mode | features | penalty | rmse [95% CI, cluster bootstrap] | iid CI | tile CI | block CI |
|---|---|---|---:|---:|---|---|---|---|
| constant | - | clipped | - | - | 0.4624 [0.4538, 0.4704] | [0.4545, 0.4704] | [0.4598, 0.4691] | [0.4543, 0.4717] |
| convnext_tiny field [allsub, gray, ln=none, area=logN] | primary | clipped | 3841 | 10 | 0.4257 [0.4118, 0.4402] | [0.4110, 0.4403] | [0.4063, 0.4361] | [0.4119, 0.4401] |
| convnext_tiny field [v1, gray, ln=none, area=logN] | comparison | clipped | 3841 | 3.16 | 0.4197 [0.4043, 0.4363] | [0.4030, 0.4356] | [0.3951, 0.4343] | [0.4036, 0.4353] |
| convnext_tiny field [nosub, gray, ln=none, area=logN] | comparison | clipped | 3841 | 3.16 | 0.4167 [0.4011, 0.4331] | [0.4004, 0.4327] | [0.3865, 0.4313] | [0.3987, 0.4336] |
| convnext_tiny field [allsub, gray, ln=none, area=logN] | primary | unclipped | 3841 | 10 | 0.4258 [0.4118, 0.4403] | [0.4111, 0.4405] | [0.4063, 0.4361] | [0.4121, 0.4402] |
| convnext_tiny field [v1, gray, ln=none, area=logN] | comparison | unclipped | 3841 | 10 | 0.4199 [0.4057, 0.4352] | [0.4048, 0.4340] | [0.3976, 0.4326] | [0.4053, 0.4338] |
| convnext_tiny field [nosub, gray, ln=none, area=logN] | comparison | unclipped | 3841 | 3.16 | 0.4167 [0.4011, 0.4331] | [0.4004, 0.4327] | [0.3865, 0.4313] | [0.3987, 0.4336] |
| convnext_tiny field [allsub, gray, ln=none, area=logN_free] | primary | clipped | 3841 | 10 | 0.4267 [0.4122, 0.4432] | [0.4107, 0.4422] | [0.4064, 0.4413] | [0.4129, 0.4410] |
| convnext_tiny field [v1, gray, ln=none, area=logN_free] | comparison | clipped | 3841 | 10 | 0.4207 [0.4055, 0.4372] | [0.4044, 0.4358] | [0.3972, 0.4370] | [0.4064, 0.4352] |
| convnext_tiny field [nosub, gray, ln=none, area=logN_free] | comparison | clipped | 3841 | 3.16 | 0.4171 [0.4006, 0.4338] | [0.4005, 0.4336] | [0.3872, 0.4322] | [0.4007, 0.4335] |
| convnext_tiny field [allsub, gray, ln=none, area=logN_free] | primary | unclipped | 3841 | 10 | 0.4267 [0.4122, 0.4432] | [0.4107, 0.4422] | [0.4064, 0.4413] | [0.4129, 0.4410] |
| convnext_tiny field [v1, gray, ln=none, area=logN_free] | comparison | unclipped | 3841 | 10 | 0.4207 [0.4055, 0.4372] | [0.4044, 0.4358] | [0.3972, 0.4370] | [0.4064, 0.4352] |
| convnext_tiny field [nosub, gray, ln=none, area=logN_free] | comparison | unclipped | 3841 | 3.16 | 0.4171 [0.4006, 0.4338] | [0.4005, 0.4336] | [0.3872, 0.4322] | [0.4007, 0.4335] |
| convnext_tiny field [allsub, gray, ln=none, area=none] | primary | clipped | 3840 | 10 | 0.4259 [0.4120, 0.4405] | [0.4113, 0.4406] | [0.4066, 0.4359] | [0.4123, 0.4404] |
| convnext_tiny field [v1, gray, ln=none, area=none] | comparison | clipped | 3840 | 3.16 | 0.4199 [0.4049, 0.4364] | [0.4028, 0.4361] | [0.3956, 0.4342] | [0.4039, 0.4353] |
| convnext_tiny field [nosub, gray, ln=none, area=none] | comparison | clipped | 3840 | 3.16 | 0.4171 [0.4015, 0.4335] | [0.4008, 0.4332] | [0.3870, 0.4317] | [0.3990, 0.4340] |
| convnext_tiny field [allsub, gray, ln=none, area=none] | primary | unclipped | 3840 | 10 | 0.4260 [0.4122, 0.4405] | [0.4115, 0.4407] | [0.4066, 0.4359] | [0.4123, 0.4404] |
| convnext_tiny field [v1, gray, ln=none, area=none] | comparison | unclipped | 3840 | 10 | 0.4201 [0.4058, 0.4354] | [0.4050, 0.4344] | [0.3979, 0.4326] | [0.4054, 0.4339] |
| convnext_tiny field [nosub, gray, ln=none, area=none] | comparison | unclipped | 3840 | 3.16 | 0.4171 [0.4015, 0.4335] | [0.4008, 0.4333] | [0.3870, 0.4317] | [0.3990, 0.4340] |
| convnext_tiny field+target [allsub, gray, ln=none, area=logN] | primary | clipped | 7681 | 31.6 | 0.4221 [0.4079, 0.4382] | [0.4068, 0.4371] | [0.4044, 0.4324] | [0.4071, 0.4378] |
| convnext_tiny field+target [v1, gray, ln=none, area=logN] | comparison | clipped | 7681 | 3.16 | 0.4152 [0.3988, 0.4332] | [0.3978, 0.4320] | [0.3933, 0.4281] | [0.3987, 0.4311] |
| convnext_tiny field+target [nosub, gray, ln=none, area=logN] | comparison | clipped | 7681 | 3.16 | 0.4134 [0.3966, 0.4302] | [0.3959, 0.4305] | [0.3902, 0.4251] | [0.3955, 0.4300] |
| convnext_tiny field+target [allsub, gray, ln=none, area=logN] | primary | unclipped | 7681 | 31.6 | 0.4221 [0.4079, 0.4382] | [0.4068, 0.4371] | [0.4044, 0.4324] | [0.4071, 0.4378] |
| convnext_tiny field+target [v1, gray, ln=none, area=logN] | comparison | unclipped | 7681 | 10 | 0.4155 [0.3997, 0.4325] | [0.3985, 0.4309] | [0.3922, 0.4289] | [0.3996, 0.4311] |
| convnext_tiny field+target [nosub, gray, ln=none, area=logN] | comparison | unclipped | 7681 | 10 | 0.4138 [0.3976, 0.4302] | [0.3975, 0.4299] | [0.3880, 0.4264] | [0.3974, 0.4293] |
| convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | primary | clipped | 7681 | 31.6 | 0.4235 [0.4085, 0.4400] | [0.4062, 0.4393] | [0.4050, 0.4369] | [0.4087, 0.4385] |
| convnext_tiny field+target [v1, gray, ln=none, area=logN_free] | comparison | clipped | 7681 | 3.16 | 0.4161 [0.3994, 0.4343] | [0.3986, 0.4329] | [0.3934, 0.4305] | [0.3995, 0.4318] |
| convnext_tiny field+target [nosub, gray, ln=none, area=logN_free] | comparison | clipped | 7681 | 3.16 | 0.4143 [0.3976, 0.4309] | [0.3971, 0.4325] | [0.3909, 0.4275] | [0.3969, 0.4305] |
| convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | primary | unclipped | 7681 | 31.6 | 0.4235 [0.4085, 0.4400] | [0.4062, 0.4393] | [0.4050, 0.4369] | [0.4087, 0.4385] |
| convnext_tiny field+target [v1, gray, ln=none, area=logN_free] | comparison | unclipped | 7681 | 10 | 0.4164 [0.4006, 0.4337] | [0.3995, 0.4323] | [0.3923, 0.4320] | [0.4007, 0.4321] |
| convnext_tiny field+target [nosub, gray, ln=none, area=logN_free] | comparison | unclipped | 7681 | 10 | 0.4146 [0.3987, 0.4309] | [0.3979, 0.4312] | [0.3888, 0.4276] | [0.3987, 0.4295] |
| convnext_tiny field+target [allsub, gray, ln=none, area=none] | primary | clipped | 7680 | 31.6 | 0.4221 [0.4079, 0.4382] | [0.4068, 0.4372] | [0.4044, 0.4324] | [0.4071, 0.4378] |
| convnext_tiny field+target [v1, gray, ln=none, area=none] | comparison | clipped | 7680 | 3.16 | 0.4152 [0.3987, 0.4332] | [0.3978, 0.4320] | [0.3934, 0.4280] | [0.3987, 0.4311] |
| convnext_tiny field+target [nosub, gray, ln=none, area=none] | comparison | clipped | 7680 | 3.16 | 0.4134 [0.3966, 0.4302] | [0.3959, 0.4305] | [0.3902, 0.4250] | [0.3954, 0.4299] |
| convnext_tiny field+target [allsub, gray, ln=none, area=none] | primary | unclipped | 7680 | 31.6 | 0.4221 [0.4079, 0.4382] | [0.4068, 0.4372] | [0.4044, 0.4324] | [0.4071, 0.4378] |
| convnext_tiny field+target [v1, gray, ln=none, area=none] | comparison | unclipped | 7680 | 10 | 0.4155 [0.3997, 0.4325] | [0.3985, 0.4309] | [0.3922, 0.4288] | [0.3996, 0.4311] |
| convnext_tiny field+target [nosub, gray, ln=none, area=none] | comparison | unclipped | 7680 | 10 | 0.4138 [0.3977, 0.4302] | [0.3975, 0.4299] | [0.3880, 0.4264] | [0.3974, 0.4294] |
| resnet18 field [allsub, gray, ln=none, area=logN] | primary | clipped | 2561 | 10 | 0.4304 [0.4172, 0.4437] | [0.4174, 0.4433] | [0.4076, 0.4474] | [0.4167, 0.4434] |
| resnet18 field [v1, gray, ln=none, area=logN] | comparison | clipped | 2561 | 3.16 | 0.4258 [0.4117, 0.4414] | [0.4102, 0.4406] | [0.3995, 0.4390] | [0.4123, 0.4388] |
| resnet18 field [nosub, gray, ln=none, area=logN] | comparison | clipped | 2561 | 3.16 | 0.4213 [0.4062, 0.4364] | [0.4060, 0.4372] | [0.3921, 0.4364] | [0.4069, 0.4360] |
| resnet18 field [allsub, gray, ln=none, area=logN] | primary | unclipped | 2561 | 10 | 0.4304 [0.4172, 0.4437] | [0.4174, 0.4433] | [0.4076, 0.4474] | [0.4167, 0.4434] |
| resnet18 field [v1, gray, ln=none, area=logN] | comparison | unclipped | 2561 | 3.16 | 0.4260 [0.4121, 0.4417] | [0.4105, 0.4408] | [0.4002, 0.4390] | [0.4128, 0.4389] |
| resnet18 field [nosub, gray, ln=none, area=logN] | comparison | unclipped | 2561 | 3.16 | 0.4214 [0.4063, 0.4365] | [0.4060, 0.4372] | [0.3923, 0.4365] | [0.4071, 0.4362] |
| resnet18 field [allsub, gray, ln=none, area=logN_free] | primary | clipped | 2561 | 10 | 0.4288 [0.4144, 0.4437] | [0.4144, 0.4434] | [0.4077, 0.4496] | [0.4141, 0.4427] |
| resnet18 field [v1, gray, ln=none, area=logN_free] | comparison | clipped | 2561 | 3.16 | 0.4268 [0.4117, 0.4434] | [0.4101, 0.4430] | [0.4002, 0.4437] | [0.4138, 0.4404] |
| resnet18 field [nosub, gray, ln=none, area=logN_free] | comparison | clipped | 2561 | 3.16 | 0.4218 [0.4056, 0.4379] | [0.4052, 0.4373] | [0.3952, 0.4349] | [0.4084, 0.4356] |
| resnet18 field [allsub, gray, ln=none, area=logN_free] | primary | unclipped | 2561 | 10 | 0.4288 [0.4144, 0.4437] | [0.4144, 0.4434] | [0.4077, 0.4496] | [0.4141, 0.4427] |
| resnet18 field [v1, gray, ln=none, area=logN_free] | comparison | unclipped | 2561 | 10 | 0.4269 [0.4126, 0.4416] | [0.4121, 0.4413] | [0.4063, 0.4447] | [0.4144, 0.4404] |
| resnet18 field [nosub, gray, ln=none, area=logN_free] | comparison | unclipped | 2561 | 3.16 | 0.4221 [0.4062, 0.4381] | [0.4053, 0.4376] | [0.3961, 0.4349] | [0.4087, 0.4356] |
| resnet18 field [allsub, gray, ln=none, area=none] | primary | clipped | 2560 | 10 | 0.4311 [0.4181, 0.4445] | [0.4180, 0.4440] | [0.4082, 0.4478] | [0.4172, 0.4440] |
| resnet18 field [v1, gray, ln=none, area=none] | comparison | clipped | 2560 | 3.16 | 0.4266 [0.4127, 0.4420] | [0.4109, 0.4413] | [0.4005, 0.4394] | [0.4133, 0.4395] |
| resnet18 field [nosub, gray, ln=none, area=none] | comparison | clipped | 2560 | 3.16 | 0.4222 [0.4071, 0.4372] | [0.4073, 0.4381] | [0.3927, 0.4387] | [0.4078, 0.4372] |
| resnet18 field [allsub, gray, ln=none, area=none] | primary | unclipped | 2560 | 10 | 0.4311 [0.4181, 0.4445] | [0.4180, 0.4440] | [0.4082, 0.4478] | [0.4172, 0.4440] |
| resnet18 field [v1, gray, ln=none, area=none] | comparison | unclipped | 2560 | 10 | 0.4268 [0.4143, 0.4396] | [0.4140, 0.4395] | [0.4067, 0.4382] | [0.4150, 0.4377] |
| resnet18 field [nosub, gray, ln=none, area=none] | comparison | unclipped | 2560 | 3.16 | 0.4223 [0.4071, 0.4373] | [0.4073, 0.4381] | [0.3928, 0.4388] | [0.4078, 0.4372] |
| resnet18 field+target [allsub, gray, ln=none, area=logN] | primary | clipped | 5121 | 31.6 | 0.4275 [0.4150, 0.4405] | [0.4146, 0.4392] | [0.4064, 0.4409] | [0.4138, 0.4402] |
| resnet18 field+target [v1, gray, ln=none, area=logN] | comparison | clipped | 5121 | 10 | 0.4229 [0.4093, 0.4380] | [0.4090, 0.4369] | [0.3993, 0.4358] | [0.4092, 0.4357] |
| resnet18 field+target [nosub, gray, ln=none, area=logN] | comparison | clipped | 5121 | 3.16 | 0.4187 [0.4022, 0.4355] | [0.4015, 0.4352] | [0.3901, 0.4326] | [0.4029, 0.4333] |
| resnet18 field+target [allsub, gray, ln=none, area=logN] | primary | unclipped | 5121 | 31.6 | 0.4275 [0.4150, 0.4405] | [0.4146, 0.4392] | [0.4064, 0.4409] | [0.4138, 0.4402] |
| resnet18 field+target [v1, gray, ln=none, area=logN] | comparison | unclipped | 5121 | 10 | 0.4235 [0.4095, 0.4384] | [0.4095, 0.4374] | [0.3993, 0.4360] | [0.4099, 0.4362] |
| resnet18 field+target [nosub, gray, ln=none, area=logN] | comparison | unclipped | 5121 | 10 | 0.4191 [0.4048, 0.4338] | [0.4045, 0.4343] | [0.3947, 0.4321] | [0.4049, 0.4328] |
| resnet18 field+target [allsub, gray, ln=none, area=logN_free] | primary | clipped | 5121 | 31.6 | 0.4275 [0.4134, 0.4429] | [0.4131, 0.4415] | [0.4075, 0.4467] | [0.4134, 0.4419] |
| resnet18 field+target [v1, gray, ln=none, area=logN_free] | comparison | clipped | 5121 | 10 | 0.4243 [0.4098, 0.4401] | [0.4085, 0.4397] | [0.4007, 0.4404] | [0.4096, 0.4386] |
| resnet18 field+target [nosub, gray, ln=none, area=logN_free] | comparison | clipped | 5121 | 3.16 | 0.4201 [0.4032, 0.4374] | [0.4020, 0.4364] | [0.3936, 0.4339] | [0.4052, 0.4346] |
| resnet18 field+target [allsub, gray, ln=none, area=logN_free] | primary | unclipped | 5121 | 31.6 | 0.4275 [0.4134, 0.4429] | [0.4131, 0.4415] | [0.4075, 0.4467] | [0.4134, 0.4419] |
| resnet18 field+target [v1, gray, ln=none, area=logN_free] | comparison | unclipped | 5121 | 10 | 0.4249 [0.4106, 0.4410] | [0.4092, 0.4400] | [0.4007, 0.4408] | [0.4107, 0.4386] |
| resnet18 field+target [nosub, gray, ln=none, area=logN_free] | comparison | unclipped | 5121 | 10 | 0.4206 [0.4049, 0.4362] | [0.4040, 0.4351] | [0.3974, 0.4331] | [0.4070, 0.4338] |
| resnet18 field+target [allsub, gray, ln=none, area=none] | primary | clipped | 5120 | 31.6 | 0.4276 [0.4151, 0.4406] | [0.4147, 0.4393] | [0.4065, 0.4409] | [0.4139, 0.4403] |
| resnet18 field+target [v1, gray, ln=none, area=none] | comparison | clipped | 5120 | 10 | 0.4230 [0.4094, 0.4380] | [0.4091, 0.4370] | [0.3994, 0.4357] | [0.4093, 0.4357] |
| resnet18 field+target [nosub, gray, ln=none, area=none] | comparison | clipped | 5120 | 3.16 | 0.4188 [0.4023, 0.4355] | [0.4017, 0.4353] | [0.3900, 0.4328] | [0.4028, 0.4335] |
| resnet18 field+target [allsub, gray, ln=none, area=none] | primary | unclipped | 5120 | 31.6 | 0.4276 [0.4151, 0.4406] | [0.4147, 0.4393] | [0.4065, 0.4409] | [0.4139, 0.4403] |
| resnet18 field+target [v1, gray, ln=none, area=none] | comparison | unclipped | 5120 | 10 | 0.4236 [0.4096, 0.4386] | [0.4096, 0.4376] | [0.3995, 0.4358] | [0.4099, 0.4363] |
| resnet18 field+target [nosub, gray, ln=none, area=none] | comparison | unclipped | 5120 | 10 | 0.4192 [0.4048, 0.4339] | [0.4047, 0.4344] | [0.3948, 0.4325] | [0.4048, 0.4329] |
| area only (log N_ellipse) + logN | - | clipped | 1 | 0.316 | 0.4512 [0.4410, 0.4615] | [0.4409, 0.4614] | [0.4431, 0.4612] | [0.4427, 0.4602] |
| area only (log N_ellipse) + logN | - | unclipped | 1 | 0.316 | 0.4512 [0.4410, 0.4615] | [0.4409, 0.4614] | [0.4431, 0.4612] | [0.4427, 0.4602] |
| area only (log N_ellipse) + logN_free | - | clipped | 1 | 100* | 0.4518 [0.4399, 0.4636] | [0.4398, 0.4637] | [0.4420, 0.4641] | [0.4423, 0.4616] |
| area only (log N_ellipse) + logN_free | - | unclipped | 1 | 100* | 0.4518 [0.4399, 0.4636] | [0.4398, 0.4637] | [0.4420, 0.4641] | [0.4423, 0.4616] |
| brightness-only (ellipse + field) [allsub] | primary | clipped | 20 | 0.0001* | 0.4286 [0.4144, 0.4432] | [0.4135, 0.4425] | [0.4062, 0.4412] | [0.4141, 0.4434] |
| brightness-only (ellipse + field) [v1] | comparison | clipped | 20 | 0.01 | 0.4262 [0.4106, 0.4415] | [0.4101, 0.4414] | [0.4033, 0.4409] | [0.4119, 0.4398] |
| brightness-only (ellipse + field) [nosub] | comparison | clipped | 20 | 0.0316 | 0.4272 [0.4124, 0.4421] | [0.4124, 0.4417] | [0.4058, 0.4475] | [0.4146, 0.4400] |
| brightness-only (ellipse + field) [allsub] | primary | unclipped | 20 | 0.0001* | 0.4294 [0.4147, 0.4445] | [0.4145, 0.4436] | [0.4062, 0.4432] | [0.4144, 0.4444] |
| brightness-only (ellipse + field) [v1] | comparison | unclipped | 20 | 0.01 | 0.4262 [0.4106, 0.4415] | [0.4101, 0.4414] | [0.4033, 0.4410] | [0.4119, 0.4398] |
| brightness-only (ellipse + field) [nosub] | comparison | unclipped | 20 | 0.0316 | 0.4272 [0.4124, 0.4421] | [0.4124, 0.4417] | [0.4058, 0.4475] | [0.4146, 0.4400] |
| brightness-only (field only, ellipse-free) [allsub] + logN | primary | clipped | 11 | 0.0001* | 0.4315 [0.4178, 0.4455] | [0.4171, 0.4467] | [0.4106, 0.4457] | [0.4193, 0.4441] |
| brightness-only (field only, ellipse-free) [v1] + logN | comparison | clipped | 11 | 0.001 | 0.4267 [0.4118, 0.4422] | [0.4113, 0.4415] | [0.4035, 0.4431] | [0.4134, 0.4402] |
| brightness-only (field only, ellipse-free) [nosub] + logN | comparison | clipped | 11 | 0.01 | 0.4302 [0.4155, 0.4448] | [0.4152, 0.4446] | [0.4101, 0.4504] | [0.4172, 0.4426] |
| brightness-only (field only, ellipse-free) [allsub] + logN | primary | unclipped | 11 | 0.0001* | 0.4315 [0.4179, 0.4455] | [0.4171, 0.4467] | [0.4106, 0.4457] | [0.4193, 0.4441] |
| brightness-only (field only, ellipse-free) [v1] + logN | comparison | unclipped | 11 | 0.001 | 0.4267 [0.4118, 0.4422] | [0.4113, 0.4415] | [0.4035, 0.4431] | [0.4134, 0.4402] |
| brightness-only (field only, ellipse-free) [nosub] + logN | comparison | unclipped | 11 | 0.01 | 0.4302 [0.4155, 0.4448] | [0.4152, 0.4446] | [0.4101, 0.4504] | [0.4172, 0.4426] |
| brightness-only (field only, ellipse-free) [allsub] + logN_free | primary | clipped | 11 | 0.0001* | 0.4315 [0.4178, 0.4455] | [0.4171, 0.4467] | [0.4106, 0.4457] | [0.4193, 0.4441] |
| brightness-only (field only, ellipse-free) [v1] + logN_free | comparison | clipped | 11 | 0.001 | 0.4267 [0.4118, 0.4422] | [0.4113, 0.4415] | [0.4035, 0.4431] | [0.4134, 0.4402] |
| brightness-only (field only, ellipse-free) [nosub] + logN_free | comparison | clipped | 11 | 0.01 | 0.4303 [0.4155, 0.4450] | [0.4153, 0.4448] | [0.4102, 0.4506] | [0.4173, 0.4428] |
| brightness-only (field only, ellipse-free) [allsub] + logN_free | primary | unclipped | 11 | 0.0001* | 0.4315 [0.4179, 0.4455] | [0.4171, 0.4467] | [0.4106, 0.4457] | [0.4193, 0.4441] |
| brightness-only (field only, ellipse-free) [v1] + logN_free | comparison | unclipped | 11 | 0.001 | 0.4267 [0.4118, 0.4422] | [0.4113, 0.4415] | [0.4035, 0.4431] | [0.4134, 0.4402] |
| brightness-only (field only, ellipse-free) [nosub] + logN_free | comparison | unclipped | 11 | 0.01 | 0.4303 [0.4155, 0.4450] | [0.4153, 0.4448] | [0.4102, 0.4506] | [0.4173, 0.4428] |
| brightness-only (field only, ellipse-free) [allsub] | primary | clipped | 10 | 0.0001* | 0.4373 [0.4245, 0.4494] | [0.4248, 0.4500] | [0.4164, 0.4479] | [0.4243, 0.4490] |
| brightness-only (field only, ellipse-free) [v1] | comparison | clipped | 10 | 0.001 | 0.4339 [0.4202, 0.4470] | [0.4203, 0.4473] | [0.4097, 0.4470] | [0.4199, 0.4465] |
| brightness-only (field only, ellipse-free) [nosub] | comparison | clipped | 10 | 0.00316 | 0.4372 [0.4243, 0.4503] | [0.4240, 0.4496] | [0.4155, 0.4532] | [0.4230, 0.4492] |
| brightness-only (field only, ellipse-free) [allsub] | primary | unclipped | 10 | 0.0001* | 0.4373 [0.4245, 0.4494] | [0.4248, 0.4500] | [0.4164, 0.4479] | [0.4243, 0.4490] |
| brightness-only (field only, ellipse-free) [v1] | comparison | unclipped | 10 | 0.001 | 0.4339 [0.4202, 0.4470] | [0.4203, 0.4473] | [0.4097, 0.4470] | [0.4199, 0.4465] |
| brightness-only (field only, ellipse-free) [nosub] | comparison | unclipped | 10 | 0.00316 | 0.4372 [0.4243, 0.4503] | [0.4240, 0.4496] | [0.4155, 0.4532] | [0.4230, 0.4492] |

### Sample B, buffer 0 arcmin, task presence (validation clumps 2,759; training 10,863)

| configuration | role | mode | features | penalty | log_loss [95% CI, cluster bootstrap] | iid CI | tile CI | block CI |
|---|---|---|---:|---:|---|---|---|---|
| constant | - | - | - | - | 0.5115 [0.4914, 0.5317] | [0.4926, 0.5313] | [0.4835, 0.5486] | [0.4771, 0.5461] |
| convnext_tiny field [allsub, gray, ln=map, area=logN] | primary | - | 3841 | 0.316 | 0.4468 [0.4268, 0.4659] | [0.4279, 0.4681] | [0.4220, 0.4818] | [0.4144, 0.4751] |
| convnext_tiny field [v1, gray, ln=map, area=logN] | comparison | - | 3841 | 0.316 | 0.4434 [0.4233, 0.4627] | [0.4229, 0.4638] | [0.4192, 0.4781] | [0.4116, 0.4721] |
| convnext_tiny field [allsub, gray, ln=map, area=none] | primary | - | 3840 | 0.316 | 0.4477 [0.4276, 0.4671] | [0.4284, 0.4693] | [0.4227, 0.4828] | [0.4153, 0.4762] |
| convnext_tiny field [v1, gray, ln=map, area=none] | comparison | - | 3840 | 0.316 | 0.4444 [0.4242, 0.4640] | [0.4242, 0.4649] | [0.4200, 0.4792] | [0.4124, 0.4727] |
| convnext_tiny field+target [allsub, gray, ln=map, area=logN] | primary | - | 7681 | 1 | 0.4377 [0.4175, 0.4571] | [0.4183, 0.4580] | [0.4137, 0.4746] | [0.4041, 0.4673] |
| convnext_tiny field+target [v1, gray, ln=map, area=logN] | comparison | - | 7681 | 1 | 0.4354 [0.4162, 0.4546] | [0.4159, 0.4559] | [0.4125, 0.4708] | [0.4019, 0.4648] |
| convnext_tiny field+target [allsub, gray, ln=map, area=none] | primary | - | 7680 | 1 | 0.4378 [0.4176, 0.4573] | [0.4184, 0.4581] | [0.4138, 0.4748] | [0.4041, 0.4675] |
| convnext_tiny field+target [v1, gray, ln=map, area=none] | comparison | - | 7680 | 1 | 0.4355 [0.4162, 0.4547] | [0.4159, 0.4560] | [0.4126, 0.4709] | [0.4019, 0.4650] |
| convnext_tiny field [allsub, gray, ln=none, area=logN] | primary | - | 3841 | 0.316 | 0.4471 [0.4266, 0.4665] | [0.4286, 0.4685] | [0.4243, 0.4803] | [0.4140, 0.4759] |
| convnext_tiny field [v1, gray, ln=none, area=logN] | comparison | - | 3841 | 0.316 | 0.4438 [0.4235, 0.4633] | [0.4236, 0.4643] | [0.4205, 0.4766] | [0.4119, 0.4722] |
| convnext_tiny field [nosub, gray, ln=none, area=logN] | comparison | - | 3841 | 0.316 | 0.4431 [0.4234, 0.4633] | [0.4237, 0.4633] | [0.4226, 0.4748] | [0.4109, 0.4714] |
| convnext_tiny field [allsub, gray, ln=none, area=logN_free] | primary | - | 3841 | 1 | 0.4450 [0.4261, 0.4637] | [0.4272, 0.4645] | [0.4246, 0.4761] | [0.4123, 0.4721] |
| convnext_tiny field [v1, gray, ln=none, area=logN_free] | comparison | - | 3841 | 0.316 | 0.4417 [0.4215, 0.4612] | [0.4213, 0.4622] | [0.4192, 0.4743] | [0.4109, 0.4697] |
| convnext_tiny field [nosub, gray, ln=none, area=logN_free] | comparison | - | 3841 | 0.316 | 0.4415 [0.4212, 0.4613] | [0.4209, 0.4615] | [0.4213, 0.4726] | [0.4093, 0.4698] |
| convnext_tiny field [allsub, gray, ln=none, area=none] | primary | - | 3840 | 1 | 0.4476 [0.4284, 0.4667] | [0.4295, 0.4677] | [0.4263, 0.4795] | [0.4144, 0.4759] |
| convnext_tiny field [v1, gray, ln=none, area=none] | comparison | - | 3840 | 0.316 | 0.4447 [0.4244, 0.4643] | [0.4247, 0.4655] | [0.4213, 0.4776] | [0.4127, 0.4732] |
| convnext_tiny field [nosub, gray, ln=none, area=none] | comparison | - | 3840 | 0.316 | 0.4440 [0.4242, 0.4642] | [0.4243, 0.4644] | [0.4234, 0.4758] | [0.4115, 0.4723] |
| convnext_tiny field+target [allsub, gray, ln=none, area=logN] | primary | - | 7681 | 1 | 0.4390 [0.4187, 0.4586] | [0.4192, 0.4597] | [0.4166, 0.4735] | [0.4063, 0.4679] |
| convnext_tiny field+target [v1, gray, ln=none, area=logN] | comparison | - | 7681 | 1 | 0.4371 [0.4177, 0.4564] | [0.4172, 0.4577] | [0.4145, 0.4712] | [0.4036, 0.4657] |
| convnext_tiny field+target [nosub, gray, ln=none, area=logN] | comparison | - | 7681 | 1 | 0.4398 [0.4199, 0.4602] | [0.4204, 0.4595] | [0.4173, 0.4733] | [0.4072, 0.4685] |
| convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | primary | - | 7681 | 1 | 0.4370 [0.4165, 0.4563] | [0.4177, 0.4581] | [0.4151, 0.4707] | [0.4048, 0.4649] |
| convnext_tiny field+target [v1, gray, ln=none, area=logN_free] | comparison | - | 7681 | 1 | 0.4353 [0.4154, 0.4546] | [0.4154, 0.4555] | [0.4133, 0.4688] | [0.4026, 0.4641] |
| convnext_tiny field+target [nosub, gray, ln=none, area=logN_free] | comparison | - | 7681 | 1 | 0.4384 [0.4184, 0.4583] | [0.4189, 0.4585] | [0.4171, 0.4708] | [0.4063, 0.4672] |
| convnext_tiny field+target [allsub, gray, ln=none, area=none] | primary | - | 7680 | 1 | 0.4392 [0.4188, 0.4587] | [0.4194, 0.4598] | [0.4167, 0.4737] | [0.4065, 0.4680] |
| convnext_tiny field+target [v1, gray, ln=none, area=none] | comparison | - | 7680 | 1 | 0.4372 [0.4179, 0.4566] | [0.4172, 0.4578] | [0.4146, 0.4713] | [0.4036, 0.4659] |
| convnext_tiny field+target [nosub, gray, ln=none, area=none] | comparison | - | 7680 | 1 | 0.4399 [0.4200, 0.4603] | [0.4205, 0.4596] | [0.4174, 0.4734] | [0.4073, 0.4686] |
| convnext_tiny field [allsub, gray, ln=pooled, area=logN] | primary | - | 3841 | 0.316 | 0.4468 [0.4261, 0.4662] | [0.4283, 0.4678] | [0.4234, 0.4798] | [0.4135, 0.4755] |
| convnext_tiny field [v1, gray, ln=pooled, area=logN] | comparison | - | 3841 | 0.316 | 0.4441 [0.4237, 0.4632] | [0.4238, 0.4644] | [0.4203, 0.4771] | [0.4123, 0.4724] |
| convnext_tiny field [allsub, gray, ln=pooled, area=none] | primary | - | 3840 | 1 | 0.4471 [0.4279, 0.4659] | [0.4293, 0.4670] | [0.4260, 0.4787] | [0.4138, 0.4754] |
| convnext_tiny field [v1, gray, ln=pooled, area=none] | comparison | - | 3840 | 0.316 | 0.4451 [0.4246, 0.4642] | [0.4248, 0.4655] | [0.4210, 0.4782] | [0.4131, 0.4736] |
| convnext_tiny field+target [allsub, gray, ln=pooled, area=logN] | primary | - | 7681 | 1 | 0.4373 [0.4171, 0.4568] | [0.4178, 0.4583] | [0.4147, 0.4721] | [0.4043, 0.4670] |
| convnext_tiny field+target [v1, gray, ln=pooled, area=logN] | comparison | - | 7681 | 1 | 0.4359 [0.4165, 0.4552] | [0.4160, 0.4561] | [0.4143, 0.4692] | [0.4026, 0.4656] |
| convnext_tiny field+target [allsub, gray, ln=pooled, area=none] | primary | - | 7680 | 1 | 0.4375 [0.4173, 0.4570] | [0.4180, 0.4585] | [0.4149, 0.4723] | [0.4044, 0.4672] |
| convnext_tiny field+target [v1, gray, ln=pooled, area=none] | comparison | - | 7680 | 1 | 0.4360 [0.4166, 0.4554] | [0.4161, 0.4562] | [0.4144, 0.4693] | [0.4027, 0.4657] |
| resnet18 field [allsub, gray, ln=none, area=logN] | primary | - | 2561 | 0.316 | 0.4526 [0.4338, 0.4716] | [0.4349, 0.4729] | [0.4248, 0.4886] | [0.4198, 0.4817] |
| resnet18 field [v1, gray, ln=none, area=logN] | comparison | - | 2561 | 0.316 | 0.4490 [0.4297, 0.4686] | [0.4303, 0.4690] | [0.4280, 0.4783] | [0.4169, 0.4781] |
| resnet18 field [nosub, gray, ln=none, area=logN] | comparison | - | 2561 | 0.316 | 0.4472 [0.4277, 0.4669] | [0.4286, 0.4676] | [0.4298, 0.4718] | [0.4142, 0.4772] |
| resnet18 field [allsub, gray, ln=none, area=logN_free] | primary | - | 2561 | 0.316 | 0.4516 [0.4330, 0.4705] | [0.4338, 0.4716] | [0.4243, 0.4874] | [0.4190, 0.4808] |
| resnet18 field [v1, gray, ln=none, area=logN_free] | comparison | - | 2561 | 0.316 | 0.4479 [0.4287, 0.4676] | [0.4291, 0.4680] | [0.4273, 0.4769] | [0.4161, 0.4773] |
| resnet18 field [nosub, gray, ln=none, area=logN_free] | comparison | - | 2561 | 0.316 | 0.4460 [0.4262, 0.4657] | [0.4273, 0.4659] | [0.4292, 0.4701] | [0.4133, 0.4752] |
| resnet18 field [allsub, gray, ln=none, area=none] | primary | - | 2560 | 0.316 | 0.4530 [0.4342, 0.4720] | [0.4353, 0.4732] | [0.4251, 0.4891] | [0.4203, 0.4822] |
| resnet18 field [v1, gray, ln=none, area=none] | comparison | - | 2560 | 0.316 | 0.4495 [0.4302, 0.4690] | [0.4307, 0.4693] | [0.4283, 0.4788] | [0.4173, 0.4787] |
| resnet18 field [nosub, gray, ln=none, area=none] | comparison | - | 2560 | 0.316 | 0.4478 [0.4283, 0.4674] | [0.4291, 0.4683] | [0.4302, 0.4725] | [0.4145, 0.4781] |
| resnet18 field+target [allsub, gray, ln=none, area=logN] | primary | - | 5121 | 1 | 0.4465 [0.4277, 0.4652] | [0.4285, 0.4666] | [0.4173, 0.4836] | [0.4152, 0.4750] |
| resnet18 field+target [v1, gray, ln=none, area=logN] | comparison | - | 5121 | 1 | 0.4446 [0.4255, 0.4639] | [0.4261, 0.4638] | [0.4237, 0.4747] | [0.4126, 0.4734] |
| resnet18 field+target [nosub, gray, ln=none, area=logN] | comparison | - | 5121 | 1 | 0.4453 [0.4261, 0.4650] | [0.4269, 0.4649] | [0.4288, 0.4702] | [0.4119, 0.4747] |
| resnet18 field+target [allsub, gray, ln=none, area=logN_free] | primary | - | 5121 | 1 | 0.4444 [0.4254, 0.4629] | [0.4260, 0.4644] | [0.4157, 0.4808] | [0.4127, 0.4723] |
| resnet18 field+target [v1, gray, ln=none, area=logN_free] | comparison | - | 5121 | 1 | 0.4424 [0.4234, 0.4616] | [0.4234, 0.4620] | [0.4219, 0.4719] | [0.4109, 0.4706] |
| resnet18 field+target [nosub, gray, ln=none, area=logN_free] | comparison | - | 5121 | 1 | 0.4436 [0.4243, 0.4631] | [0.4250, 0.4632] | [0.4279, 0.4677] | [0.4104, 0.4727] |
| resnet18 field+target [allsub, gray, ln=none, area=none] | primary | - | 5120 | 1 | 0.4468 [0.4279, 0.4654] | [0.4289, 0.4669] | [0.4176, 0.4839] | [0.4153, 0.4752] |
| resnet18 field+target [v1, gray, ln=none, area=none] | comparison | - | 5120 | 1 | 0.4448 [0.4257, 0.4640] | [0.4263, 0.4640] | [0.4239, 0.4750] | [0.4128, 0.4736] |
| resnet18 field+target [nosub, gray, ln=none, area=none] | comparison | - | 5120 | 1 | 0.4454 [0.4262, 0.4651] | [0.4270, 0.4650] | [0.4289, 0.4704] | [0.4120, 0.4749] |
| convnext_tiny field+target [allsub, gray_clip, ln=none, area=logN] | primary | - | 7681 | 1 | 0.4394 [0.4192, 0.4585] | [0.4201, 0.4602] | [0.4174, 0.4733] | [0.4059, 0.4685] |
| convnext_tiny field+target [v1, gray_clip, ln=none, area=logN] | comparison | - | 7681 | 1 | 0.4368 [0.4174, 0.4559] | [0.4175, 0.4575] | [0.4148, 0.4703] | [0.4039, 0.4651] |
| convnext_tiny field+target [allsub, gray_clip, ln=none, area=none] | primary | - | 7680 | 1 | 0.4395 [0.4193, 0.4586] | [0.4203, 0.4603] | [0.4175, 0.4734] | [0.4060, 0.4687] |
| convnext_tiny field+target [v1, gray_clip, ln=none, area=none] | comparison | - | 7680 | 1 | 0.4370 [0.4175, 0.4561] | [0.4176, 0.4576] | [0.4149, 0.4704] | [0.4040, 0.4652] |
| resnet18 field+target [allsub, gray_clip, ln=none, area=logN] | primary | - | 5121 | 1 | 0.4478 [0.4292, 0.4663] | [0.4297, 0.4678] | [0.4221, 0.4812] | [0.4144, 0.4784] |
| resnet18 field+target [v1, gray_clip, ln=none, area=logN] | comparison | - | 5121 | 1 | 0.4438 [0.4244, 0.4639] | [0.4252, 0.4635] | [0.4199, 0.4758] | [0.4108, 0.4729] |
| resnet18 field+target [allsub, gray_clip, ln=none, area=none] | primary | - | 5120 | 1 | 0.4481 [0.4295, 0.4667] | [0.4299, 0.4681] | [0.4223, 0.4815] | [0.4146, 0.4786] |
| resnet18 field+target [v1, gray_clip, ln=none, area=none] | comparison | - | 5120 | 1 | 0.4440 [0.4246, 0.4640] | [0.4255, 0.4637] | [0.4201, 0.4760] | [0.4110, 0.4732] |
| convnext_tiny field+target [allsub, gray_imagenet, ln=none, area=logN] | primary | - | 7681 | 1 | 0.4396 [0.4194, 0.4585] | [0.4212, 0.4595] | [0.4169, 0.4744] | [0.4076, 0.4669] |
| convnext_tiny field+target [v1, gray_imagenet, ln=none, area=logN] | comparison | - | 7681 | 1 | 0.4362 [0.4167, 0.4559] | [0.4172, 0.4558] | [0.4125, 0.4697] | [0.4045, 0.4635] |
| convnext_tiny field+target [allsub, gray_imagenet, ln=none, area=none] | primary | - | 7680 | 1 | 0.4396 [0.4195, 0.4586] | [0.4213, 0.4596] | [0.4170, 0.4745] | [0.4076, 0.4670] |
| convnext_tiny field+target [v1, gray_imagenet, ln=none, area=none] | comparison | - | 7680 | 1 | 0.4363 [0.4168, 0.4560] | [0.4173, 0.4559] | [0.4126, 0.4698] | [0.4046, 0.4636] |
| resnet18 field+target [allsub, gray_imagenet, ln=none, area=logN] | primary | - | 5121 | 1 | 0.4518 [0.4324, 0.4701] | [0.4338, 0.4715] | [0.4282, 0.4819] | [0.4199, 0.4810] |
| resnet18 field+target [v1, gray_imagenet, ln=none, area=logN] | comparison | - | 5121 | 3.16 | 0.4679 [0.4411, 0.5036] | [0.4401, 0.5026] | [0.4385, 0.4877] | [0.4266, 0.5122] |
| resnet18 field+target [allsub, gray_imagenet, ln=none, area=none] | primary | - | 5120 | 1 | 0.4520 [0.4326, 0.4703] | [0.4339, 0.4715] | [0.4284, 0.4820] | [0.4200, 0.4811] |
| resnet18 field+target [v1, gray_imagenet, ln=none, area=none] | comparison | - | 5120 | 3.16 | 0.4679 [0.4411, 0.5036] | [0.4401, 0.5026] | [0.4385, 0.4877] | [0.4266, 0.5122] |
| convnext_tiny field+target [allsub, rgb2, ln=none, area=logN] | primary | - | 3073 | 0.316 | 0.4338 [0.4152, 0.4549] | [0.4140, 0.4550] | [0.4118, 0.4677] | [0.4016, 0.4636] |
| convnext_tiny field+target [v1, rgb2, ln=none, area=logN] | comparison | - | 3073 | 0.316 | 0.4339 [0.4136, 0.4564] | [0.4129, 0.4559] | [0.4121, 0.4675] | [0.4006, 0.4658] |
| convnext_tiny field+target [allsub, rgb2, ln=none, area=none] | primary | - | 3072 | 0.316 | 0.4342 [0.4155, 0.4554] | [0.4145, 0.4553] | [0.4122, 0.4682] | [0.4020, 0.4639] |
| convnext_tiny field+target [v1, rgb2, ln=none, area=none] | comparison | - | 3072 | 0.316 | 0.4342 [0.4137, 0.4570] | [0.4131, 0.4563] | [0.4123, 0.4678] | [0.4009, 0.4661] |
| resnet18 field+target [allsub, rgb2, ln=none, area=logN] | primary | - | 2049 | 0.316 | 0.4528 [0.4340, 0.4716] | [0.4346, 0.4741] | [0.4296, 0.4886] | [0.4203, 0.4836] |
| resnet18 field+target [v1, rgb2, ln=none, area=logN] | comparison | - | 2049 | 0.316 | 0.4489 [0.4288, 0.4694] | [0.4294, 0.4692] | [0.4291, 0.4778] | [0.4170, 0.4785] |
| resnet18 field+target [allsub, rgb2, ln=none, area=none] | primary | - | 2048 | 0.316 | 0.4535 [0.4346, 0.4723] | [0.4353, 0.4748] | [0.4301, 0.4894] | [0.4209, 0.4844] |
| resnet18 field+target [v1, rgb2, ln=none, area=none] | comparison | - | 2048 | 0.316 | 0.4494 [0.4293, 0.4698] | [0.4298, 0.4698] | [0.4294, 0.4784] | [0.4173, 0.4791] |
| convnext_tiny field+target [allsub, rgb2_clip, ln=none, area=logN] | primary | - | 3073 | 1 | 0.4376 [0.4187, 0.4571] | [0.4183, 0.4575] | [0.4155, 0.4715] | [0.4047, 0.4670] |
| convnext_tiny field+target [v1, rgb2_clip, ln=none, area=logN] | comparison | - | 3073 | 0.316 | 0.4339 [0.4129, 0.4558] | [0.4131, 0.4561] | [0.4102, 0.4705] | [0.4002, 0.4664] |
| convnext_tiny field+target [allsub, rgb2_clip, ln=none, area=none] | primary | - | 3072 | 1 | 0.4377 [0.4188, 0.4573] | [0.4184, 0.4577] | [0.4157, 0.4717] | [0.4047, 0.4671] |
| convnext_tiny field+target [v1, rgb2_clip, ln=none, area=none] | comparison | - | 3072 | 0.316 | 0.4342 [0.4131, 0.4561] | [0.4133, 0.4563] | [0.4104, 0.4708] | [0.4003, 0.4667] |
| resnet18 field+target [allsub, rgb2_clip, ln=none, area=logN] | primary | - | 2049 | 1 | 0.4523 [0.4342, 0.4701] | [0.4348, 0.4721] | [0.4288, 0.4860] | [0.4217, 0.4808] |
| resnet18 field+target [v1, rgb2_clip, ln=none, area=logN] | comparison | - | 2049 | 1 | 0.4525 [0.4322, 0.4718] | [0.4339, 0.4731] | [0.4285, 0.4825] | [0.4209, 0.4819] |
| resnet18 field+target [allsub, rgb2_clip, ln=none, area=none] | primary | - | 2048 | 1 | 0.4525 [0.4345, 0.4703] | [0.4351, 0.4723] | [0.4289, 0.4863] | [0.4219, 0.4810] |
| resnet18 field+target [v1, rgb2_clip, ln=none, area=none] | comparison | - | 2048 | 1 | 0.4526 [0.4323, 0.4719] | [0.4341, 0.4732] | [0.4286, 0.4827] | [0.4211, 0.4821] |
| convnext_tiny field+target [allsub, rgb2_imagenet, ln=none, area=logN] | primary | - | 3073 | 0.316 | 0.4351 [0.4157, 0.4560] | [0.4149, 0.4555] | [0.4125, 0.4700] | [0.4022, 0.4647] |
| convnext_tiny field+target [v1, rgb2_imagenet, ln=none, area=logN] | comparison | - | 3073 | 0.316 | 0.4280 [0.4071, 0.4504] | [0.4070, 0.4498] | [0.4061, 0.4618] | [0.3953, 0.4590] |
| convnext_tiny field+target [allsub, rgb2_imagenet, ln=none, area=none] | primary | - | 3072 | 0.316 | 0.4355 [0.4160, 0.4565] | [0.4153, 0.4559] | [0.4128, 0.4704] | [0.4026, 0.4652] |
| convnext_tiny field+target [v1, rgb2_imagenet, ln=none, area=none] | comparison | - | 3072 | 0.316 | 0.4284 [0.4076, 0.4508] | [0.4074, 0.4504] | [0.4065, 0.4623] | [0.3955, 0.4594] |
| resnet18 field+target [allsub, rgb2_imagenet, ln=none, area=logN] | primary | - | 2049 | 1 | 0.4565 [0.4386, 0.4738] | [0.4394, 0.4751] | [0.4380, 0.4838] | [0.4268, 0.4842] |
| resnet18 field+target [v1, rgb2_imagenet, ln=none, area=logN] | comparison | - | 2049 | 1 | 0.4456 [0.4261, 0.4648] | [0.4267, 0.4658] | [0.4237, 0.4793] | [0.4140, 0.4743] |
| resnet18 field+target [allsub, rgb2_imagenet, ln=none, area=none] | primary | - | 2048 | 1 | 0.4566 [0.4387, 0.4739] | [0.4395, 0.4753] | [0.4381, 0.4840] | [0.4269, 0.4843] |
| resnet18 field+target [v1, rgb2_imagenet, ln=none, area=none] | comparison | - | 2048 | 1 | 0.4457 [0.4263, 0.4650] | [0.4268, 0.4659] | [0.4238, 0.4794] | [0.4141, 0.4746] |
| area only (log N_ellipse) + logN | - | - | 1 | 0.316 | 0.5111 [0.4911, 0.5315] | [0.4921, 0.5310] | [0.4829, 0.5482] | [0.4763, 0.5461] |
| area only (log N_ellipse) + logN_free | - | - | 1 | 100* | 0.5117 [0.4918, 0.5323] | [0.4925, 0.5319] | [0.4830, 0.5487] | [0.4766, 0.5474] |
| brightness-only (ellipse + field) [allsub] | primary | - | 20 | 0.00316 | 0.4660 [0.4480, 0.4856] | [0.4471, 0.4865] | [0.4451, 0.4981] | [0.4353, 0.4933] |
| brightness-only (ellipse + field) [v1] | comparison | - | 20 | 0.0001* | 0.4358 [0.4149, 0.4570] | [0.4153, 0.4593] | [0.4156, 0.4668] | [0.4042, 0.4642] |
| brightness-only (ellipse + field) [nosub] | comparison | - | 20 | 0.0001* | 0.4395 [0.4176, 0.4618] | [0.4187, 0.4618] | [0.4184, 0.4718] | [0.4076, 0.4681] |
| brightness-only (field only, ellipse-free) [allsub] + logN | primary | - | 11 | 0.00316 | 0.4812 [0.4636, 0.4998] | [0.4638, 0.4993] | [0.4582, 0.5132] | [0.4479, 0.5115] |
| brightness-only (field only, ellipse-free) [v1] + logN | comparison | - | 11 | 0.0001* | 0.4583 [0.4366, 0.4786] | [0.4376, 0.4809] | [0.4386, 0.4885] | [0.4252, 0.4881] |
| brightness-only (field only, ellipse-free) [nosub] + logN | comparison | - | 11 | 0.0001* | 0.4600 [0.4381, 0.4809] | [0.4387, 0.4825] | [0.4398, 0.4913] | [0.4274, 0.4892] |
| brightness-only (field only, ellipse-free) [allsub] + logN_free | primary | - | 11 | 0.00316 | 0.4812 [0.4636, 0.4998] | [0.4638, 0.4993] | [0.4582, 0.5132] | [0.4480, 0.5116] |
| brightness-only (field only, ellipse-free) [v1] + logN_free | comparison | - | 11 | 0.0001* | 0.4583 [0.4367, 0.4787] | [0.4376, 0.4810] | [0.4387, 0.4885] | [0.4253, 0.4882] |
| brightness-only (field only, ellipse-free) [nosub] + logN_free | comparison | - | 11 | 0.0001* | 0.4600 [0.4382, 0.4809] | [0.4387, 0.4825] | [0.4398, 0.4913] | [0.4274, 0.4892] |
| brightness-only (field only, ellipse-free) [allsub] | primary | - | 10 | 0.00316 | 0.4806 [0.4630, 0.4987] | [0.4632, 0.4982] | [0.4587, 0.5120] | [0.4476, 0.5102] |
| brightness-only (field only, ellipse-free) [v1] | comparison | - | 10 | 0.0001* | 0.4579 [0.4367, 0.4782] | [0.4373, 0.4801] | [0.4384, 0.4880] | [0.4254, 0.4872] |
| brightness-only (field only, ellipse-free) [nosub] | comparison | - | 10 | 0.0001* | 0.4592 [0.4373, 0.4805] | [0.4387, 0.4816] | [0.4390, 0.4904] | [0.4273, 0.4875] |

### Sample B, buffer 0 arcmin, task binary_class (validation clumps 569; training 2,300)

| configuration | role | mode | features | penalty | log_loss [95% CI, cluster bootstrap] | iid CI | tile CI | block CI |
|---|---|---|---:|---:|---|---|---|---|
| constant | - | - | - | - | 0.6649 [0.6531, 0.6785] | [0.6523, 0.6775] | [0.6554, 0.6767] | [0.6512, 0.6804] |
| convnext_tiny field [allsub, gray, ln=map, area=logN] | primary | - | 3841 | 1 | 0.5692 [0.5341, 0.6055] | [0.5335, 0.6040] | [0.5148, 0.6057] | [0.5371, 0.6059] |
| convnext_tiny field [v1, gray, ln=map, area=logN] | comparison | - | 3841 | 1 | 0.5587 [0.5225, 0.5929] | [0.5232, 0.5945] | [0.4920, 0.6006] | [0.5238, 0.5962] |
| convnext_tiny field [allsub, gray, ln=map, area=none] | primary | - | 3840 | 1 | 0.5697 [0.5348, 0.6066] | [0.5341, 0.6048] | [0.5157, 0.6049] | [0.5375, 0.6069] |
| convnext_tiny field [v1, gray, ln=map, area=none] | comparison | - | 3840 | 1 | 0.5591 [0.5232, 0.5933] | [0.5237, 0.5955] | [0.4927, 0.5999] | [0.5241, 0.5967] |
| convnext_tiny field+target [allsub, gray, ln=map, area=logN] | primary | - | 7681 | 3.16 | 0.5594 [0.5233, 0.5971] | [0.5229, 0.5957] | [0.5082, 0.6019] | [0.5247, 0.6000] |
| convnext_tiny field+target [v1, gray, ln=map, area=logN] | comparison | - | 7681 | 1 | 0.5497 [0.5109, 0.5890] | [0.5103, 0.5898] | [0.4866, 0.5966] | [0.5117, 0.5909] |
| convnext_tiny field+target [allsub, gray, ln=map, area=none] | primary | - | 7680 | 3.16 | 0.5595 [0.5233, 0.5970] | [0.5229, 0.5956] | [0.5082, 0.6018] | [0.5247, 0.6001] |
| convnext_tiny field+target [v1, gray, ln=map, area=none] | comparison | - | 7680 | 1 | 0.5497 [0.5109, 0.5891] | [0.5103, 0.5899] | [0.4868, 0.5965] | [0.5118, 0.5910] |
| convnext_tiny field [allsub, gray, ln=none, area=logN] | primary | - | 3841 | 3.16 | 0.5695 [0.5377, 0.6020] | [0.5384, 0.5996] | [0.5199, 0.6008] | [0.5403, 0.6029] |
| convnext_tiny field [v1, gray, ln=none, area=logN] | comparison | - | 3841 | 1 | 0.5611 [0.5241, 0.5974] | [0.5260, 0.5972] | [0.4953, 0.6019] | [0.5261, 0.5988] |
| convnext_tiny field [nosub, gray, ln=none, area=logN] | comparison | - | 3841 | 1 | 0.5584 [0.5238, 0.5936] | [0.5227, 0.5928] | [0.4914, 0.5931] | [0.5209, 0.5986] |
| convnext_tiny field [allsub, gray, ln=none, area=logN_free] | primary | - | 3841 | 3.16 | 0.5701 [0.5364, 0.6057] | [0.5355, 0.6030] | [0.5153, 0.6179] | [0.5374, 0.6058] |
| convnext_tiny field [v1, gray, ln=none, area=logN_free] | comparison | - | 3841 | 1 | 0.5626 [0.5264, 0.6023] | [0.5249, 0.5994] | [0.4926, 0.6145] | [0.5262, 0.6008] |
| convnext_tiny field [nosub, gray, ln=none, area=logN_free] | comparison | - | 3841 | 1 | 0.5590 [0.5231, 0.5962] | [0.5199, 0.5949] | [0.4894, 0.6017] | [0.5225, 0.6002] |
| convnext_tiny field [allsub, gray, ln=none, area=none] | primary | - | 3840 | 3.16 | 0.5698 [0.5379, 0.6023] | [0.5389, 0.5999] | [0.5203, 0.6006] | [0.5404, 0.6036] |
| convnext_tiny field [v1, gray, ln=none, area=none] | comparison | - | 3840 | 1 | 0.5615 [0.5243, 0.5971] | [0.5271, 0.5981] | [0.4961, 0.6013] | [0.5263, 0.5992] |
| convnext_tiny field [nosub, gray, ln=none, area=none] | comparison | - | 3840 | 1 | 0.5590 [0.5240, 0.5943] | [0.5236, 0.5934] | [0.4923, 0.5936] | [0.5210, 0.5992] |
| convnext_tiny field+target [allsub, gray, ln=none, area=logN] | primary | - | 7681 | 3.16 | 0.5614 [0.5260, 0.5988] | [0.5261, 0.5969] | [0.5120, 0.6002] | [0.5255, 0.6025] |
| convnext_tiny field+target [v1, gray, ln=none, area=logN] | comparison | - | 7681 | 1 | 0.5521 [0.5124, 0.5918] | [0.5129, 0.5920] | [0.4903, 0.5937] | [0.5146, 0.5919] |
| convnext_tiny field+target [nosub, gray, ln=none, area=logN] | comparison | - | 7681 | 1 | 0.5498 [0.5132, 0.5871] | [0.5102, 0.5888] | [0.4935, 0.5852] | [0.5111, 0.5902] |
| convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | primary | - | 7681 | 3.16 | 0.5632 [0.5274, 0.6014] | [0.5261, 0.6011] | [0.5104, 0.6107] | [0.5274, 0.6039] |
| convnext_tiny field+target [v1, gray, ln=none, area=logN_free] | comparison | - | 7681 | 1 | 0.5537 [0.5139, 0.5946] | [0.5145, 0.5932] | [0.4890, 0.6023] | [0.5155, 0.5938] |
| convnext_tiny field+target [nosub, gray, ln=none, area=logN_free] | comparison | - | 7681 | 1 | 0.5518 [0.5150, 0.5889] | [0.5120, 0.5907] | [0.4936, 0.5918] | [0.5141, 0.5924] |
| convnext_tiny field+target [allsub, gray, ln=none, area=none] | primary | - | 7680 | 3.16 | 0.5614 [0.5261, 0.5989] | [0.5261, 0.5968] | [0.5121, 0.6000] | [0.5255, 0.6026] |
| convnext_tiny field+target [v1, gray, ln=none, area=none] | comparison | - | 7680 | 1 | 0.5520 [0.5124, 0.5918] | [0.5129, 0.5920] | [0.4904, 0.5934] | [0.5146, 0.5918] |
| convnext_tiny field+target [nosub, gray, ln=none, area=none] | comparison | - | 7680 | 1 | 0.5497 [0.5131, 0.5871] | [0.5102, 0.5888] | [0.4935, 0.5850] | [0.5111, 0.5902] |
| convnext_tiny field [allsub, gray, ln=pooled, area=logN] | primary | - | 3841 | 3.16 | 0.5712 [0.5389, 0.6039] | [0.5405, 0.6013] | [0.5204, 0.6029] | [0.5422, 0.6046] |
| convnext_tiny field [v1, gray, ln=pooled, area=logN] | comparison | - | 3841 | 1 | 0.5621 [0.5256, 0.5978] | [0.5273, 0.5980] | [0.4961, 0.6009] | [0.5279, 0.5993] |
| convnext_tiny field [allsub, gray, ln=pooled, area=none] | primary | - | 3840 | 3.16 | 0.5716 [0.5392, 0.6045] | [0.5409, 0.6018] | [0.5209, 0.6027] | [0.5424, 0.6053] |
| convnext_tiny field [v1, gray, ln=pooled, area=none] | comparison | - | 3840 | 1 | 0.5626 [0.5259, 0.5979] | [0.5283, 0.5981] | [0.4970, 0.6003] | [0.5283, 0.5997] |
| convnext_tiny field+target [allsub, gray, ln=pooled, area=logN] | primary | - | 7681 | 3.16 | 0.5596 [0.5233, 0.5976] | [0.5227, 0.5963] | [0.5065, 0.6022] | [0.5230, 0.6002] |
| convnext_tiny field+target [v1, gray, ln=pooled, area=logN] | comparison | - | 7681 | 1 | 0.5482 [0.5094, 0.5872] | [0.5087, 0.5895] | [0.4837, 0.5949] | [0.5108, 0.5880] |
| convnext_tiny field+target [allsub, gray, ln=pooled, area=none] | primary | - | 7680 | 3.16 | 0.5596 [0.5233, 0.5976] | [0.5226, 0.5963] | [0.5066, 0.6021] | [0.5228, 0.6002] |
| convnext_tiny field+target [v1, gray, ln=pooled, area=none] | comparison | - | 7680 | 1 | 0.5482 [0.5092, 0.5871] | [0.5086, 0.5896] | [0.4838, 0.5946] | [0.5106, 0.5879] |
| resnet18 field [allsub, gray, ln=none, area=logN] | primary | - | 2561 | 1 | 0.5785 [0.5476, 0.6120] | [0.5465, 0.6117] | [0.5175, 0.6240] | [0.5449, 0.6148] |
| resnet18 field [v1, gray, ln=none, area=logN] | comparison | - | 2561 | 1 | 0.5677 [0.5376, 0.6002] | [0.5382, 0.5986] | [0.5033, 0.6061] | [0.5390, 0.5991] |
| resnet18 field [nosub, gray, ln=none, area=logN] | comparison | - | 2561 | 1 | 0.5640 [0.5319, 0.5998] | [0.5306, 0.5975] | [0.4979, 0.5981] | [0.5310, 0.5983] |
| resnet18 field [allsub, gray, ln=none, area=logN_free] | primary | - | 2561 | 3.16 | 0.5754 [0.5448, 0.6067] | [0.5438, 0.6066] | [0.5213, 0.6307] | [0.5452, 0.6072] |
| resnet18 field [v1, gray, ln=none, area=logN_free] | comparison | - | 2561 | 1 | 0.5700 [0.5370, 0.6061] | [0.5362, 0.6032] | [0.5021, 0.6250] | [0.5379, 0.6039] |
| resnet18 field [nosub, gray, ln=none, area=logN_free] | comparison | - | 2561 | 1 | 0.5655 [0.5314, 0.6037] | [0.5299, 0.6010] | [0.4995, 0.6038] | [0.5333, 0.6000] |
| resnet18 field [allsub, gray, ln=none, area=none] | primary | - | 2560 | 1 | 0.5804 [0.5486, 0.6135] | [0.5490, 0.6135] | [0.5191, 0.6246] | [0.5464, 0.6169] |
| resnet18 field [v1, gray, ln=none, area=none] | comparison | - | 2560 | 1 | 0.5688 [0.5387, 0.6016] | [0.5397, 0.6000] | [0.5048, 0.6052] | [0.5403, 0.6001] |
| resnet18 field [nosub, gray, ln=none, area=none] | comparison | - | 2560 | 1 | 0.5651 [0.5335, 0.6011] | [0.5318, 0.5989] | [0.4990, 0.6011] | [0.5316, 0.6000] |
| resnet18 field+target [allsub, gray, ln=none, area=logN] | primary | - | 5121 | 3.16 | 0.5706 [0.5407, 0.6015] | [0.5413, 0.6010] | [0.5131, 0.6058] | [0.5402, 0.6045] |
| resnet18 field+target [v1, gray, ln=none, area=logN] | comparison | - | 5121 | 1 | 0.5623 [0.5271, 0.6000] | [0.5289, 0.5991] | [0.4990, 0.5950] | [0.5268, 0.5999] |
| resnet18 field+target [nosub, gray, ln=none, area=logN] | comparison | - | 5121 | 1 | 0.5598 [0.5231, 0.5988] | [0.5240, 0.5964] | [0.4986, 0.5916] | [0.5232, 0.5970] |
| resnet18 field+target [allsub, gray, ln=none, area=logN_free] | primary | - | 5121 | 3.16 | 0.5717 [0.5377, 0.6055] | [0.5383, 0.6045] | [0.5117, 0.6238] | [0.5390, 0.6072] |
| resnet18 field+target [v1, gray, ln=none, area=logN_free] | comparison | - | 5121 | 1 | 0.5655 [0.5285, 0.6052] | [0.5292, 0.6045] | [0.4998, 0.6083] | [0.5292, 0.6048] |
| resnet18 field+target [nosub, gray, ln=none, area=logN_free] | comparison | - | 5121 | 1 | 0.5628 [0.5243, 0.6039] | [0.5247, 0.6011] | [0.5026, 0.5940] | [0.5273, 0.6018] |
| resnet18 field+target [allsub, gray, ln=none, area=none] | primary | - | 5120 | 3.16 | 0.5709 [0.5410, 0.6015] | [0.5417, 0.6012] | [0.5135, 0.6055] | [0.5404, 0.6051] |
| resnet18 field+target [v1, gray, ln=none, area=none] | comparison | - | 5120 | 1 | 0.5624 [0.5269, 0.6000] | [0.5292, 0.5993] | [0.4992, 0.5951] | [0.5271, 0.6001] |
| resnet18 field+target [nosub, gray, ln=none, area=none] | comparison | - | 5120 | 1 | 0.5599 [0.5232, 0.5988] | [0.5241, 0.5964] | [0.4986, 0.5925] | [0.5232, 0.5974] |
| convnext_tiny field+target [allsub, gray_clip, ln=none, area=logN] | primary | - | 7681 | 3.16 | 0.5618 [0.5274, 0.5969] | [0.5260, 0.5972] | [0.5196, 0.5962] | [0.5286, 0.6009] |
| convnext_tiny field+target [v1, gray_clip, ln=none, area=logN] | comparison | - | 7681 | 1 | 0.5519 [0.5122, 0.5913] | [0.5122, 0.5925] | [0.4990, 0.5970] | [0.5163, 0.5896] |
| convnext_tiny field+target [allsub, gray_clip, ln=none, area=none] | primary | - | 7680 | 3.16 | 0.5618 [0.5275, 0.5970] | [0.5260, 0.5972] | [0.5197, 0.5960] | [0.5285, 0.6010] |
| convnext_tiny field+target [v1, gray_clip, ln=none, area=none] | comparison | - | 7680 | 1 | 0.5519 [0.5123, 0.5914] | [0.5121, 0.5924] | [0.4991, 0.5967] | [0.5162, 0.5896] |
| resnet18 field+target [allsub, gray_clip, ln=none, area=logN] | primary | - | 5121 | 3.16 | 0.5704 [0.5392, 0.6033] | [0.5400, 0.6033] | [0.5047, 0.6111] | [0.5387, 0.6047] |
| resnet18 field+target [v1, gray_clip, ln=none, area=logN] | comparison | - | 5121 | 3.16 | 0.5683 [0.5367, 0.6034] | [0.5384, 0.6001] | [0.5135, 0.5983] | [0.5399, 0.5980] |
| resnet18 field+target [allsub, gray_clip, ln=none, area=none] | primary | - | 5120 | 3.16 | 0.5708 [0.5394, 0.6033] | [0.5402, 0.6032] | [0.5051, 0.6109] | [0.5391, 0.6052] |
| resnet18 field+target [v1, gray_clip, ln=none, area=none] | comparison | - | 5120 | 3.16 | 0.5685 [0.5371, 0.6035] | [0.5387, 0.6002] | [0.5138, 0.5988] | [0.5399, 0.5982] |
| convnext_tiny field+target [allsub, gray_imagenet, ln=none, area=logN] | primary | - | 7681 | 3.16 | 0.5615 [0.5283, 0.5980] | [0.5269, 0.5972] | [0.5126, 0.6057] | [0.5257, 0.6025] |
| convnext_tiny field+target [v1, gray_imagenet, ln=none, area=logN] | comparison | - | 7681 | 3.16 | 0.5567 [0.5225, 0.5930] | [0.5216, 0.5945] | [0.4970, 0.5876] | [0.5190, 0.5972] |
| convnext_tiny field+target [allsub, gray_imagenet, ln=none, area=none] | primary | - | 7680 | 3.16 | 0.5615 [0.5283, 0.5978] | [0.5268, 0.5972] | [0.5126, 0.6055] | [0.5256, 0.6025] |
| convnext_tiny field+target [v1, gray_imagenet, ln=none, area=none] | comparison | - | 7680 | 3.16 | 0.5567 [0.5225, 0.5930] | [0.5216, 0.5945] | [0.4971, 0.5875] | [0.5189, 0.5971] |
| resnet18 field+target [allsub, gray_imagenet, ln=none, area=logN] | primary | - | 5121 | 3.16 | 0.5743 [0.5443, 0.6054] | [0.5439, 0.6051] | [0.5187, 0.6063] | [0.5433, 0.6060] |
| resnet18 field+target [v1, gray_imagenet, ln=none, area=logN] | comparison | - | 5121 | 100* | 0.6658 [0.6128, 0.7488] | [0.6122, 0.7492] | [0.5995, 0.7526] | [0.6156, 0.7503] |
| resnet18 field+target [allsub, gray_imagenet, ln=none, area=none] | primary | - | 5120 | 3.16 | 0.5747 [0.5445, 0.6059] | [0.5444, 0.6052] | [0.5193, 0.6071] | [0.5436, 0.6065] |
| resnet18 field+target [v1, gray_imagenet, ln=none, area=none] | comparison | - | 5120 | 100* | 0.6659 [0.6129, 0.7489] | [0.6122, 0.7494] | [0.5995, 0.7527] | [0.6157, 0.7504] |
| convnext_tiny field+target [allsub, rgb2, ln=none, area=logN] | primary | - | 3073 | 3.16 | 0.5572 [0.5239, 0.5908] | [0.5236, 0.5921] | [0.4991, 0.6023] | [0.5221, 0.5974] |
| convnext_tiny field+target [v1, rgb2, ln=none, area=logN] | comparison | - | 3073 | 3.16 | 0.5532 [0.5204, 0.5870] | [0.5183, 0.5886] | [0.4946, 0.5942] | [0.5234, 0.5857] |
| convnext_tiny field+target [allsub, rgb2, ln=none, area=none] | primary | - | 3072 | 3.16 | 0.5572 [0.5239, 0.5909] | [0.5235, 0.5922] | [0.4991, 0.6021] | [0.5221, 0.5974] |
| convnext_tiny field+target [v1, rgb2, ln=none, area=none] | comparison | - | 3072 | 3.16 | 0.5532 [0.5205, 0.5868] | [0.5184, 0.5887] | [0.4947, 0.5939] | [0.5234, 0.5856] |
| resnet18 field+target [allsub, rgb2, ln=none, area=logN] | primary | - | 2049 | 1 | 0.5716 [0.5408, 0.6050] | [0.5406, 0.6032] | [0.5308, 0.6007] | [0.5417, 0.6044] |
| resnet18 field+target [v1, rgb2, ln=none, area=logN] | comparison | - | 2049 | 3.16 | 0.5797 [0.5528, 0.6074] | [0.5521, 0.6063] | [0.5242, 0.6146] | [0.5526, 0.6067] |
| resnet18 field+target [allsub, rgb2, ln=none, area=none] | primary | - | 2048 | 1 | 0.5723 [0.5416, 0.6056] | [0.5411, 0.6030] | [0.5323, 0.6000] | [0.5423, 0.6054] |
| resnet18 field+target [v1, rgb2, ln=none, area=none] | comparison | - | 2048 | 3.16 | 0.5801 [0.5534, 0.6077] | [0.5528, 0.6068] | [0.5249, 0.6142] | [0.5529, 0.6069] |
| convnext_tiny field+target [allsub, rgb2_clip, ln=none, area=logN] | primary | - | 3073 | 1 | 0.5604 [0.5244, 0.5974] | [0.5245, 0.5990] | [0.5049, 0.6118] | [0.5227, 0.6048] |
| convnext_tiny field+target [v1, rgb2_clip, ln=none, area=logN] | comparison | - | 3073 | 1 | 0.5531 [0.5158, 0.5921] | [0.5140, 0.5915] | [0.4916, 0.5973] | [0.5208, 0.5881] |
| convnext_tiny field+target [allsub, rgb2_clip, ln=none, area=none] | primary | - | 3072 | 1 | 0.5605 [0.5245, 0.5975] | [0.5246, 0.5990] | [0.5050, 0.6115] | [0.5229, 0.6050] |
| convnext_tiny field+target [v1, rgb2_clip, ln=none, area=none] | comparison | - | 3072 | 1 | 0.5531 [0.5160, 0.5917] | [0.5141, 0.5917] | [0.4918, 0.5967] | [0.5208, 0.5882] |
| resnet18 field+target [allsub, rgb2_clip, ln=none, area=logN] | primary | - | 2049 | 1 | 0.5780 [0.5459, 0.6115] | [0.5472, 0.6104] | [0.5337, 0.6051] | [0.5477, 0.6120] |
| resnet18 field+target [v1, rgb2_clip, ln=none, area=logN] | comparison | - | 2049 | 3.16 | 0.5796 [0.5505, 0.6084] | [0.5514, 0.6081] | [0.5286, 0.6060] | [0.5537, 0.6055] |
| resnet18 field+target [allsub, rgb2_clip, ln=none, area=none] | primary | - | 2048 | 1 | 0.5789 [0.5474, 0.6123] | [0.5486, 0.6110] | [0.5352, 0.6046] | [0.5488, 0.6132] |
| resnet18 field+target [v1, rgb2_clip, ln=none, area=none] | comparison | - | 2048 | 3.16 | 0.5800 [0.5509, 0.6088] | [0.5522, 0.6085] | [0.5292, 0.6063] | [0.5539, 0.6061] |
| convnext_tiny field+target [allsub, rgb2_imagenet, ln=none, area=logN] | primary | - | 3073 | 3.16 | 0.5563 [0.5224, 0.5895] | [0.5233, 0.5908] | [0.5010, 0.5935] | [0.5224, 0.5967] |
| convnext_tiny field+target [v1, rgb2_imagenet, ln=none, area=logN] | comparison | - | 3073 | 3.16 | 0.5482 [0.5133, 0.5856] | [0.5122, 0.5840] | [0.4792, 0.5839] | [0.5124, 0.5863] |
| convnext_tiny field+target [allsub, rgb2_imagenet, ln=none, area=none] | primary | - | 3072 | 3.16 | 0.5563 [0.5225, 0.5894] | [0.5233, 0.5908] | [0.5010, 0.5934] | [0.5225, 0.5968] |
| convnext_tiny field+target [v1, rgb2_imagenet, ln=none, area=none] | comparison | - | 3072 | 3.16 | 0.5482 [0.5134, 0.5856] | [0.5122, 0.5838] | [0.4792, 0.5839] | [0.5123, 0.5862] |
| resnet18 field+target [allsub, rgb2_imagenet, ln=none, area=logN] | primary | - | 2049 | 1 | 0.5835 [0.5488, 0.6177] | [0.5496, 0.6178] | [0.5391, 0.6065] | [0.5521, 0.6175] |
| resnet18 field+target [v1, rgb2_imagenet, ln=none, area=logN] | comparison | - | 2049 | 1 | 0.5728 [0.5369, 0.6089] | [0.5378, 0.6080] | [0.5134, 0.6143] | [0.5403, 0.6124] |
| resnet18 field+target [allsub, rgb2_imagenet, ln=none, area=none] | primary | - | 2048 | 1 | 0.5844 [0.5496, 0.6193] | [0.5500, 0.6184] | [0.5410, 0.6068] | [0.5526, 0.6185] |
| resnet18 field+target [v1, rgb2_imagenet, ln=none, area=none] | comparison | - | 2048 | 1 | 0.5730 [0.5370, 0.6091] | [0.5380, 0.6086] | [0.5140, 0.6132] | [0.5409, 0.6125] |
| area only (log N_ellipse) + logN | - | - | 1 | 0.0316 | 0.6420 [0.6219, 0.6626] | [0.6211, 0.6620] | [0.6237, 0.6727] | [0.6236, 0.6619] |
| area only (log N_ellipse) + logN_free | - | - | 1 | 100* | 0.6425 [0.6209, 0.6644] | [0.6200, 0.6641] | [0.6233, 0.6759] | [0.6232, 0.6640] |
| brightness-only (ellipse + field) [allsub] | primary | - | 20 | 0.00316 | 0.5708 [0.5372, 0.6055] | [0.5380, 0.6024] | [0.5098, 0.6124] | [0.5363, 0.6062] |
| brightness-only (ellipse + field) [v1] | comparison | - | 20 | 0.001 | 0.5665 [0.5309, 0.6059] | [0.5318, 0.6028] | [0.5043, 0.6149] | [0.5319, 0.6020] |
| brightness-only (ellipse + field) [nosub] | comparison | - | 20 | 0.001 | 0.5707 [0.5366, 0.6075] | [0.5359, 0.6051] | [0.5068, 0.6333] | [0.5397, 0.6024] |
| brightness-only (field only, ellipse-free) [allsub] + logN | primary | - | 11 | 0.0001* | 0.5875 [0.5537, 0.6212] | [0.5565, 0.6179] | [0.5262, 0.6326] | [0.5554, 0.6198] |
| brightness-only (field only, ellipse-free) [v1] + logN | comparison | - | 11 | 0.0001* | 0.5736 [0.5402, 0.6103] | [0.5414, 0.6080] | [0.5125, 0.6247] | [0.5411, 0.6061] |
| brightness-only (field only, ellipse-free) [nosub] + logN | comparison | - | 11 | 0.0001* | 0.5794 [0.5464, 0.6144] | [0.5461, 0.6122] | [0.5199, 0.6356] | [0.5492, 0.6116] |
| brightness-only (field only, ellipse-free) [allsub] + logN_free | primary | - | 11 | 0.0001* | 0.5875 [0.5538, 0.6212] | [0.5565, 0.6179] | [0.5263, 0.6326] | [0.5554, 0.6198] |
| brightness-only (field only, ellipse-free) [v1] + logN_free | comparison | - | 11 | 0.0001* | 0.5736 [0.5403, 0.6102] | [0.5415, 0.6079] | [0.5126, 0.6247] | [0.5412, 0.6061] |
| brightness-only (field only, ellipse-free) [nosub] + logN_free | comparison | - | 11 | 0.0001* | 0.5794 [0.5463, 0.6144] | [0.5461, 0.6122] | [0.5199, 0.6356] | [0.5493, 0.6116] |
| brightness-only (field only, ellipse-free) [allsub] | primary | - | 10 | 0.0001* | 0.6042 [0.5753, 0.6331] | [0.5770, 0.6320] | [0.5479, 0.6334] | [0.5731, 0.6356] |
| brightness-only (field only, ellipse-free) [v1] | comparison | - | 10 | 0.0001* | 0.5917 [0.5615, 0.6224] | [0.5630, 0.6208] | [0.5316, 0.6252] | [0.5621, 0.6244] |
| brightness-only (field only, ellipse-free) [nosub] | comparison | - | 10 | 0.0001* | 0.5955 [0.5673, 0.6239] | [0.5678, 0.6255] | [0.5371, 0.6360] | [0.5650, 0.6252] |

### Sample B, buffer 0 arcmin, task mean_class (validation clumps 569; training 2,300)

| configuration | role | mode | features | penalty | rmse [95% CI, cluster bootstrap] | iid CI | tile CI | block CI |
|---|---|---|---:|---:|---|---|---|---|
| constant | - | clipped | - | - | 0.4616 [0.4534, 0.4689] | [0.4539, 0.4697] | [0.4591, 0.4667] | [0.4532, 0.4716] |
| convnext_tiny field [allsub, gray, ln=map, area=logN] | primary | clipped | 3841 | 10 | 0.4247 [0.4100, 0.4393] | [0.4108, 0.4392] | [0.4054, 0.4354] | [0.4113, 0.4392] |
| convnext_tiny field [v1, gray, ln=map, area=logN] | comparison | clipped | 3841 | 3.16 | 0.4171 [0.3997, 0.4327] | [0.4019, 0.4323] | [0.3909, 0.4327] | [0.4008, 0.4334] |
| convnext_tiny field [allsub, gray, ln=map, area=logN] | primary | unclipped | 3841 | 10 | 0.4248 [0.4100, 0.4393] | [0.4108, 0.4392] | [0.4054, 0.4354] | [0.4113, 0.4392] |
| convnext_tiny field [v1, gray, ln=map, area=logN] | comparison | unclipped | 3841 | 3.16 | 0.4174 [0.4000, 0.4331] | [0.4023, 0.4326] | [0.3909, 0.4329] | [0.4011, 0.4338] |
| convnext_tiny field [allsub, gray, ln=map, area=none] | primary | clipped | 3840 | 10 | 0.4249 [0.4102, 0.4395] | [0.4109, 0.4394] | [0.4056, 0.4353] | [0.4114, 0.4393] |
| convnext_tiny field [v1, gray, ln=map, area=none] | comparison | clipped | 3840 | 3.16 | 0.4173 [0.4001, 0.4330] | [0.4026, 0.4325] | [0.3911, 0.4326] | [0.4009, 0.4337] |
| convnext_tiny field [allsub, gray, ln=map, area=none] | primary | unclipped | 3840 | 10 | 0.4250 [0.4102, 0.4395] | [0.4109, 0.4394] | [0.4056, 0.4354] | [0.4114, 0.4393] |
| convnext_tiny field [v1, gray, ln=map, area=none] | comparison | unclipped | 3840 | 3.16 | 0.4176 [0.4002, 0.4333] | [0.4026, 0.4325] | [0.3911, 0.4328] | [0.4012, 0.4340] |
| convnext_tiny field+target [allsub, gray, ln=map, area=logN] | primary | clipped | 7681 | 31.6 | 0.4204 [0.4057, 0.4356] | [0.4049, 0.4351] | [0.4016, 0.4316] | [0.4057, 0.4370] |
| convnext_tiny field+target [v1, gray, ln=map, area=logN] | comparison | clipped | 7681 | 10 | 0.4129 [0.3969, 0.4293] | [0.3973, 0.4284] | [0.3879, 0.4280] | [0.3971, 0.4287] |
| convnext_tiny field+target [allsub, gray, ln=map, area=logN] | primary | unclipped | 7681 | 31.6 | 0.4204 [0.4057, 0.4356] | [0.4049, 0.4351] | [0.4016, 0.4316] | [0.4057, 0.4370] |
| convnext_tiny field+target [v1, gray, ln=map, area=logN] | comparison | unclipped | 7681 | 10 | 0.4129 [0.3969, 0.4293] | [0.3973, 0.4284] | [0.3879, 0.4280] | [0.3971, 0.4287] |
| convnext_tiny field+target [allsub, gray, ln=map, area=none] | primary | clipped | 7680 | 31.6 | 0.4204 [0.4058, 0.4356] | [0.4049, 0.4351] | [0.4016, 0.4316] | [0.4057, 0.4370] |
| convnext_tiny field+target [v1, gray, ln=map, area=none] | comparison | clipped | 7680 | 10 | 0.4129 [0.3969, 0.4293] | [0.3973, 0.4284] | [0.3879, 0.4279] | [0.3971, 0.4288] |
| convnext_tiny field+target [allsub, gray, ln=map, area=none] | primary | unclipped | 7680 | 31.6 | 0.4204 [0.4058, 0.4356] | [0.4049, 0.4351] | [0.4016, 0.4316] | [0.4057, 0.4370] |
| convnext_tiny field+target [v1, gray, ln=map, area=none] | comparison | unclipped | 7680 | 10 | 0.4129 [0.3969, 0.4293] | [0.3973, 0.4284] | [0.3879, 0.4279] | [0.3971, 0.4288] |
| convnext_tiny field [allsub, gray, ln=none, area=logN] | primary | clipped | 3841 | 10 | 0.4252 [0.4109, 0.4397] | [0.4112, 0.4394] | [0.4067, 0.4349] | [0.4115, 0.4398] |
| convnext_tiny field [v1, gray, ln=none, area=logN] | comparison | clipped | 3841 | 3.16 | 0.4192 [0.4026, 0.4350] | [0.4042, 0.4352] | [0.3939, 0.4341] | [0.4035, 0.4349] |
| convnext_tiny field [nosub, gray, ln=none, area=logN] | comparison | clipped | 3841 | 3.16 | 0.4161 [0.3995, 0.4314] | [0.4000, 0.4318] | [0.3861, 0.4307] | [0.3981, 0.4333] |
| convnext_tiny field [allsub, gray, ln=none, area=logN] | primary | unclipped | 3841 | 10 | 0.4253 [0.4110, 0.4398] | [0.4112, 0.4395] | [0.4067, 0.4349] | [0.4115, 0.4399] |
| convnext_tiny field [v1, gray, ln=none, area=logN] | comparison | unclipped | 3841 | 10 | 0.4195 [0.4038, 0.4340] | [0.4059, 0.4337] | [0.3971, 0.4321] | [0.4047, 0.4340] |
| convnext_tiny field [nosub, gray, ln=none, area=logN] | comparison | unclipped | 3841 | 3.16 | 0.4161 [0.3995, 0.4314] | [0.4001, 0.4319] | [0.3861, 0.4308] | [0.3981, 0.4333] |
| convnext_tiny field [allsub, gray, ln=none, area=logN_free] | primary | clipped | 3841 | 10 | 0.4265 [0.4111, 0.4421] | [0.4116, 0.4413] | [0.4077, 0.4401] | [0.4131, 0.4414] |
| convnext_tiny field [v1, gray, ln=none, area=logN_free] | comparison | clipped | 3841 | 10 | 0.4207 [0.4050, 0.4363] | [0.4055, 0.4359] | [0.3975, 0.4365] | [0.4068, 0.4349] |
| convnext_tiny field [nosub, gray, ln=none, area=logN_free] | comparison | clipped | 3841 | 3.16 | 0.4168 [0.4006, 0.4329] | [0.4000, 0.4334] | [0.3871, 0.4318] | [0.3996, 0.4336] |
| convnext_tiny field [allsub, gray, ln=none, area=logN_free] | primary | unclipped | 3841 | 10 | 0.4266 [0.4111, 0.4421] | [0.4116, 0.4413] | [0.4077, 0.4401] | [0.4132, 0.4414] |
| convnext_tiny field [v1, gray, ln=none, area=logN_free] | comparison | unclipped | 3841 | 10 | 0.4207 [0.4050, 0.4363] | [0.4056, 0.4359] | [0.3975, 0.4365] | [0.4069, 0.4349] |
| convnext_tiny field [nosub, gray, ln=none, area=logN_free] | comparison | unclipped | 3841 | 3.16 | 0.4168 [0.4006, 0.4329] | [0.4000, 0.4334] | [0.3871, 0.4318] | [0.3996, 0.4336] |
| convnext_tiny field [allsub, gray, ln=none, area=none] | primary | clipped | 3840 | 10 | 0.4255 [0.4112, 0.4399] | [0.4115, 0.4396] | [0.4069, 0.4348] | [0.4117, 0.4401] |
| convnext_tiny field [v1, gray, ln=none, area=none] | comparison | clipped | 3840 | 3.16 | 0.4194 [0.4028, 0.4351] | [0.4041, 0.4353] | [0.3943, 0.4339] | [0.4039, 0.4350] |
| convnext_tiny field [nosub, gray, ln=none, area=none] | comparison | clipped | 3840 | 3.16 | 0.4165 [0.3999, 0.4317] | [0.4006, 0.4322] | [0.3866, 0.4311] | [0.3983, 0.4340] |
| convnext_tiny field [allsub, gray, ln=none, area=none] | primary | unclipped | 3840 | 10 | 0.4255 [0.4113, 0.4400] | [0.4116, 0.4397] | [0.4069, 0.4349] | [0.4117, 0.4401] |
| convnext_tiny field [v1, gray, ln=none, area=none] | comparison | unclipped | 3840 | 10 | 0.4197 [0.4039, 0.4342] | [0.4062, 0.4340] | [0.3973, 0.4320] | [0.4049, 0.4342] |
| convnext_tiny field [nosub, gray, ln=none, area=none] | comparison | unclipped | 3840 | 3.16 | 0.4165 [0.3999, 0.4317] | [0.4006, 0.4322] | [0.3866, 0.4312] | [0.3983, 0.4340] |
| convnext_tiny field+target [allsub, gray, ln=none, area=logN] | primary | clipped | 7681 | 31.6 | 0.4213 [0.4067, 0.4362] | [0.4058, 0.4366] | [0.4038, 0.4314] | [0.4069, 0.4376] |
| convnext_tiny field+target [v1, gray, ln=none, area=logN] | comparison | clipped | 7681 | 3.16 | 0.4152 [0.3983, 0.4330] | [0.3989, 0.4318] | [0.3911, 0.4288] | [0.3998, 0.4321] |
| convnext_tiny field+target [nosub, gray, ln=none, area=logN] | comparison | clipped | 7681 | 3.16 | 0.4129 [0.3963, 0.4295] | [0.3973, 0.4297] | [0.3883, 0.4252] | [0.3961, 0.4305] |
| convnext_tiny field+target [allsub, gray, ln=none, area=logN] | primary | unclipped | 7681 | 31.6 | 0.4213 [0.4067, 0.4362] | [0.4058, 0.4366] | [0.4038, 0.4314] | [0.4069, 0.4376] |
| convnext_tiny field+target [v1, gray, ln=none, area=logN] | comparison | unclipped | 7681 | 10 | 0.4155 [0.3994, 0.4319] | [0.4004, 0.4310] | [0.3908, 0.4290] | [0.4003, 0.4311] |
| convnext_tiny field+target [nosub, gray, ln=none, area=logN] | comparison | unclipped | 7681 | 10 | 0.4134 [0.3975, 0.4292] | [0.3978, 0.4286] | [0.3869, 0.4265] | [0.3977, 0.4299] |
| convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | primary | clipped | 7681 | 31.6 | 0.4231 [0.4076, 0.4381] | [0.4080, 0.4380] | [0.4055, 0.4358] | [0.4090, 0.4388] |
| convnext_tiny field+target [v1, gray, ln=none, area=logN_free] | comparison | clipped | 7681 | 3.16 | 0.4162 [0.3994, 0.4338] | [0.3998, 0.4324] | [0.3916, 0.4311] | [0.4012, 0.4331] |
| convnext_tiny field+target [nosub, gray, ln=none, area=logN_free] | comparison | clipped | 7681 | 3.16 | 0.4139 [0.3973, 0.4305] | [0.3980, 0.4308] | [0.3893, 0.4276] | [0.3976, 0.4315] |
| convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | primary | unclipped | 7681 | 31.6 | 0.4231 [0.4076, 0.4381] | [0.4080, 0.4380] | [0.4055, 0.4358] | [0.4090, 0.4388] |
| convnext_tiny field+target [v1, gray, ln=none, area=logN_free] | comparison | unclipped | 7681 | 10 | 0.4166 [0.4006, 0.4334] | [0.4009, 0.4326] | [0.3916, 0.4322] | [0.4017, 0.4320] |
| convnext_tiny field+target [nosub, gray, ln=none, area=logN_free] | comparison | unclipped | 7681 | 10 | 0.4144 [0.3987, 0.4305] | [0.3984, 0.4301] | [0.3880, 0.4274] | [0.3989, 0.4307] |
| convnext_tiny field+target [allsub, gray, ln=none, area=none] | primary | clipped | 7680 | 31.6 | 0.4214 [0.4067, 0.4363] | [0.4058, 0.4366] | [0.4038, 0.4314] | [0.4069, 0.4376] |
| convnext_tiny field+target [v1, gray, ln=none, area=none] | comparison | clipped | 7680 | 3.16 | 0.4152 [0.3983, 0.4329] | [0.3990, 0.4318] | [0.3911, 0.4287] | [0.3998, 0.4321] |
| convnext_tiny field+target [nosub, gray, ln=none, area=none] | comparison | clipped | 7680 | 3.16 | 0.4129 [0.3963, 0.4294] | [0.3972, 0.4297] | [0.3882, 0.4251] | [0.3960, 0.4305] |
| convnext_tiny field+target [allsub, gray, ln=none, area=none] | primary | unclipped | 7680 | 31.6 | 0.4214 [0.4067, 0.4363] | [0.4058, 0.4366] | [0.4038, 0.4314] | [0.4069, 0.4376] |
| convnext_tiny field+target [v1, gray, ln=none, area=none] | comparison | unclipped | 7680 | 10 | 0.4155 [0.3994, 0.4320] | [0.4004, 0.4310] | [0.3908, 0.4289] | [0.4002, 0.4311] |
| convnext_tiny field+target [nosub, gray, ln=none, area=none] | comparison | unclipped | 7680 | 3.16 | 0.4134 [0.3971, 0.4297] | [0.3977, 0.4299] | [0.3882, 0.4260] | [0.3964, 0.4312] |
| convnext_tiny field [allsub, gray, ln=pooled, area=logN] | primary | clipped | 3841 | 10 | 0.4258 [0.4114, 0.4404] | [0.4121, 0.4400] | [0.4069, 0.4356] | [0.4126, 0.4402] |
| convnext_tiny field [v1, gray, ln=pooled, area=logN] | comparison | clipped | 3841 | 3.16 | 0.4196 [0.4030, 0.4351] | [0.4046, 0.4355] | [0.3945, 0.4335] | [0.4043, 0.4351] |
| convnext_tiny field [allsub, gray, ln=pooled, area=logN] | primary | unclipped | 3841 | 10 | 0.4260 [0.4115, 0.4405] | [0.4122, 0.4401] | [0.4069, 0.4356] | [0.4126, 0.4402] |
| convnext_tiny field [v1, gray, ln=pooled, area=logN] | comparison | unclipped | 3841 | 3.16 | 0.4198 [0.4033, 0.4355] | [0.4051, 0.4356] | [0.3945, 0.4336] | [0.4046, 0.4355] |
| convnext_tiny field [allsub, gray, ln=pooled, area=none] | primary | clipped | 3840 | 10 | 0.4261 [0.4116, 0.4406] | [0.4124, 0.4402] | [0.4071, 0.4355] | [0.4128, 0.4404] |
| convnext_tiny field [v1, gray, ln=pooled, area=none] | comparison | clipped | 3840 | 3.16 | 0.4198 [0.4030, 0.4352] | [0.4051, 0.4354] | [0.3949, 0.4332] | [0.4046, 0.4352] |
| convnext_tiny field [allsub, gray, ln=pooled, area=none] | primary | unclipped | 3840 | 10 | 0.4262 [0.4116, 0.4407] | [0.4125, 0.4403] | [0.4071, 0.4357] | [0.4128, 0.4404] |
| convnext_tiny field [v1, gray, ln=pooled, area=none] | comparison | unclipped | 3840 | 10 | 0.4200 [0.4045, 0.4344] | [0.4064, 0.4342] | [0.3978, 0.4313] | [0.4056, 0.4345] |
| convnext_tiny field+target [allsub, gray, ln=pooled, area=logN] | primary | clipped | 7681 | 31.6 | 0.4204 [0.4054, 0.4359] | [0.4047, 0.4355] | [0.4013, 0.4314] | [0.4053, 0.4368] |
| convnext_tiny field+target [v1, gray, ln=pooled, area=logN] | comparison | clipped | 7681 | 10 | 0.4127 [0.3966, 0.4290] | [0.3972, 0.4284] | [0.3875, 0.4274] | [0.3972, 0.4284] |
| convnext_tiny field+target [allsub, gray, ln=pooled, area=logN] | primary | unclipped | 7681 | 31.6 | 0.4204 [0.4054, 0.4359] | [0.4047, 0.4355] | [0.4013, 0.4314] | [0.4053, 0.4368] |
| convnext_tiny field+target [v1, gray, ln=pooled, area=logN] | comparison | unclipped | 7681 | 10 | 0.4128 [0.3966, 0.4291] | [0.3972, 0.4284] | [0.3875, 0.4274] | [0.3972, 0.4284] |
| convnext_tiny field+target [allsub, gray, ln=pooled, area=none] | primary | clipped | 7680 | 31.6 | 0.4204 [0.4054, 0.4359] | [0.4047, 0.4355] | [0.4013, 0.4313] | [0.4053, 0.4368] |
| convnext_tiny field+target [v1, gray, ln=pooled, area=none] | comparison | clipped | 7680 | 10 | 0.4127 [0.3966, 0.4290] | [0.3973, 0.4284] | [0.3875, 0.4273] | [0.3971, 0.4284] |
| convnext_tiny field+target [allsub, gray, ln=pooled, area=none] | primary | unclipped | 7680 | 31.6 | 0.4204 [0.4054, 0.4359] | [0.4047, 0.4355] | [0.4013, 0.4313] | [0.4053, 0.4368] |
| convnext_tiny field+target [v1, gray, ln=pooled, area=none] | comparison | unclipped | 7680 | 10 | 0.4127 [0.3966, 0.4290] | [0.3973, 0.4284] | [0.3875, 0.4273] | [0.3971, 0.4284] |
| resnet18 field [allsub, gray, ln=none, area=logN] | primary | clipped | 2561 | 10 | 0.4292 [0.4160, 0.4415] | [0.4167, 0.4417] | [0.4090, 0.4453] | [0.4175, 0.4430] |
| resnet18 field [v1, gray, ln=none, area=logN] | comparison | clipped | 2561 | 3.16 | 0.4250 [0.4099, 0.4400] | [0.4108, 0.4389] | [0.4001, 0.4383] | [0.4123, 0.4385] |
| resnet18 field [nosub, gray, ln=none, area=logN] | comparison | clipped | 2561 | 3.16 | 0.4202 [0.4051, 0.4340] | [0.4057, 0.4347] | [0.3906, 0.4349] | [0.4058, 0.4347] |
| resnet18 field [allsub, gray, ln=none, area=logN] | primary | unclipped | 2561 | 10 | 0.4292 [0.4160, 0.4415] | [0.4167, 0.4417] | [0.4090, 0.4453] | [0.4175, 0.4430] |
| resnet18 field [v1, gray, ln=none, area=logN] | comparison | unclipped | 2561 | 3.16 | 0.4252 [0.4102, 0.4401] | [0.4109, 0.4393] | [0.4006, 0.4383] | [0.4125, 0.4386] |
| resnet18 field [nosub, gray, ln=none, area=logN] | comparison | unclipped | 2561 | 3.16 | 0.4202 [0.4051, 0.4341] | [0.4057, 0.4348] | [0.3906, 0.4350] | [0.4058, 0.4347] |
| resnet18 field [allsub, gray, ln=none, area=logN_free] | primary | clipped | 2561 | 10 | 0.4277 [0.4132, 0.4419] | [0.4135, 0.4421] | [0.4095, 0.4475] | [0.4148, 0.4422] |
| resnet18 field [v1, gray, ln=none, area=logN_free] | comparison | clipped | 2561 | 10 | 0.4265 [0.4123, 0.4408] | [0.4126, 0.4407] | [0.4074, 0.4439] | [0.4147, 0.4399] |
| resnet18 field [nosub, gray, ln=none, area=logN_free] | comparison | clipped | 2561 | 3.16 | 0.4213 [0.4054, 0.4360] | [0.4049, 0.4375] | [0.3947, 0.4353] | [0.4083, 0.4355] |
| resnet18 field [allsub, gray, ln=none, area=logN_free] | primary | unclipped | 2561 | 10 | 0.4277 [0.4132, 0.4419] | [0.4135, 0.4421] | [0.4095, 0.4475] | [0.4148, 0.4422] |
| resnet18 field [v1, gray, ln=none, area=logN_free] | comparison | unclipped | 2561 | 10 | 0.4265 [0.4123, 0.4408] | [0.4126, 0.4407] | [0.4074, 0.4439] | [0.4147, 0.4399] |
| resnet18 field [nosub, gray, ln=none, area=logN_free] | comparison | unclipped | 2561 | 3.16 | 0.4215 [0.4055, 0.4364] | [0.4051, 0.4375] | [0.3953, 0.4353] | [0.4084, 0.4357] |
| resnet18 field [allsub, gray, ln=none, area=none] | primary | clipped | 2560 | 10 | 0.4299 [0.4168, 0.4423] | [0.4172, 0.4426] | [0.4096, 0.4458] | [0.4183, 0.4436] |
| resnet18 field [v1, gray, ln=none, area=none] | comparison | clipped | 2560 | 3.16 | 0.4257 [0.4105, 0.4406] | [0.4117, 0.4400] | [0.4009, 0.4382] | [0.4131, 0.4389] |
| resnet18 field [nosub, gray, ln=none, area=none] | comparison | clipped | 2560 | 3.16 | 0.4210 [0.4059, 0.4352] | [0.4068, 0.4356] | [0.3909, 0.4371] | [0.4063, 0.4358] |
| resnet18 field [allsub, gray, ln=none, area=none] | primary | unclipped | 2560 | 10 | 0.4299 [0.4168, 0.4423] | [0.4172, 0.4426] | [0.4096, 0.4458] | [0.4183, 0.4436] |
| resnet18 field [v1, gray, ln=none, area=none] | comparison | unclipped | 2560 | 10 | 0.4258 [0.4123, 0.4386] | [0.4140, 0.4378] | [0.4068, 0.4374] | [0.4153, 0.4377] |
| resnet18 field [nosub, gray, ln=none, area=none] | comparison | unclipped | 2560 | 3.16 | 0.4211 [0.4059, 0.4354] | [0.4068, 0.4356] | [0.3909, 0.4372] | [0.4063, 0.4359] |
| resnet18 field+target [allsub, gray, ln=none, area=logN] | primary | clipped | 5121 | 31.6 | 0.4265 [0.4138, 0.4390] | [0.4138, 0.4383] | [0.4080, 0.4391] | [0.4142, 0.4397] |
| resnet18 field+target [v1, gray, ln=none, area=logN] | comparison | clipped | 5121 | 10 | 0.4235 [0.4088, 0.4378] | [0.4105, 0.4372] | [0.4007, 0.4365] | [0.4105, 0.4372] |
| resnet18 field+target [nosub, gray, ln=none, area=logN] | comparison | clipped | 5121 | 10 | 0.4192 [0.4046, 0.4334] | [0.4055, 0.4328] | [0.3944, 0.4316] | [0.4058, 0.4327] |
| resnet18 field+target [allsub, gray, ln=none, area=logN] | primary | unclipped | 5121 | 31.6 | 0.4265 [0.4138, 0.4390] | [0.4138, 0.4383] | [0.4080, 0.4391] | [0.4142, 0.4397] |
| resnet18 field+target [v1, gray, ln=none, area=logN] | comparison | unclipped | 5121 | 10 | 0.4250 [0.4097, 0.4392] | [0.4115, 0.4388] | [0.4008, 0.4401] | [0.4116, 0.4396] |
| resnet18 field+target [nosub, gray, ln=none, area=logN] | comparison | unclipped | 5121 | 31.6 | 0.4233 [0.4095, 0.4355] | [0.4108, 0.4352] | [0.4055, 0.4329] | [0.4122, 0.4361] |
| resnet18 field+target [allsub, gray, ln=none, area=logN_free] | primary | clipped | 5121 | 31.6 | 0.4265 [0.4122, 0.4406] | [0.4122, 0.4405] | [0.4089, 0.4448] | [0.4130, 0.4409] |
| resnet18 field+target [v1, gray, ln=none, area=logN_free] | comparison | clipped | 5121 | 10 | 0.4254 [0.4103, 0.4404] | [0.4113, 0.4401] | [0.4031, 0.4413] | [0.4117, 0.4404] |
| resnet18 field+target [nosub, gray, ln=none, area=logN_free] | comparison | clipped | 5121 | 3.16 | 0.4211 [0.4043, 0.4378] | [0.4044, 0.4372] | [0.3942, 0.4350] | [0.4067, 0.4360] |
| resnet18 field+target [allsub, gray, ln=none, area=logN_free] | primary | unclipped | 5121 | 31.6 | 0.4265 [0.4122, 0.4406] | [0.4122, 0.4405] | [0.4089, 0.4448] | [0.4130, 0.4409] |
| resnet18 field+target [v1, gray, ln=none, area=logN_free] | comparison | unclipped | 5121 | 31.6 | 0.4279 [0.4141, 0.4416] | [0.4140, 0.4418] | [0.4104, 0.4451] | [0.4157, 0.4416] |
| resnet18 field+target [nosub, gray, ln=none, area=logN_free] | comparison | unclipped | 5121 | 31.6 | 0.4249 [0.4102, 0.4385] | [0.4105, 0.4386] | [0.4072, 0.4372] | [0.4136, 0.4375] |
| resnet18 field+target [allsub, gray, ln=none, area=none] | primary | clipped | 5120 | 31.6 | 0.4267 [0.4140, 0.4391] | [0.4139, 0.4385] | [0.4081, 0.4392] | [0.4143, 0.4399] |
| resnet18 field+target [v1, gray, ln=none, area=none] | comparison | clipped | 5120 | 10 | 0.4236 [0.4089, 0.4378] | [0.4105, 0.4372] | [0.4008, 0.4365] | [0.4106, 0.4373] |
| resnet18 field+target [nosub, gray, ln=none, area=none] | comparison | clipped | 5120 | 10 | 0.4193 [0.4046, 0.4335] | [0.4056, 0.4330] | [0.3944, 0.4319] | [0.4059, 0.4329] |
| resnet18 field+target [allsub, gray, ln=none, area=none] | primary | unclipped | 5120 | 31.6 | 0.4267 [0.4140, 0.4391] | [0.4139, 0.4385] | [0.4081, 0.4392] | [0.4143, 0.4399] |
| resnet18 field+target [v1, gray, ln=none, area=none] | comparison | unclipped | 5120 | 10 | 0.4250 [0.4098, 0.4391] | [0.4115, 0.4388] | [0.4009, 0.4397] | [0.4117, 0.4394] |
| resnet18 field+target [nosub, gray, ln=none, area=none] | comparison | unclipped | 5120 | 31.6 | 0.4234 [0.4096, 0.4355] | [0.4109, 0.4352] | [0.4056, 0.4331] | [0.4123, 0.4363] |
| convnext_tiny field+target [allsub, gray_clip, ln=none, area=logN] | primary | clipped | 7681 | 31.6 | 0.4218 [0.4070, 0.4362] | [0.4072, 0.4364] | [0.4066, 0.4307] | [0.4072, 0.4378] |
| convnext_tiny field+target [v1, gray_clip, ln=none, area=logN] | comparison | clipped | 7681 | 10 | 0.4157 [0.3997, 0.4317] | [0.4001, 0.4316] | [0.3932, 0.4295] | [0.4012, 0.4311] |
| convnext_tiny field+target [allsub, gray_clip, ln=none, area=logN] | primary | unclipped | 7681 | 31.6 | 0.4218 [0.4070, 0.4362] | [0.4072, 0.4364] | [0.4066, 0.4307] | [0.4072, 0.4378] |
| convnext_tiny field+target [v1, gray_clip, ln=none, area=logN] | comparison | unclipped | 7681 | 10 | 0.4158 [0.3999, 0.4318] | [0.4002, 0.4316] | [0.3932, 0.4298] | [0.4012, 0.4311] |
| convnext_tiny field+target [allsub, gray_clip, ln=none, area=none] | primary | clipped | 7680 | 31.6 | 0.4218 [0.4070, 0.4362] | [0.4072, 0.4364] | [0.4066, 0.4306] | [0.4073, 0.4379] |
| convnext_tiny field+target [v1, gray_clip, ln=none, area=none] | comparison | clipped | 7680 | 10 | 0.4157 [0.3997, 0.4317] | [0.4001, 0.4316] | [0.3932, 0.4295] | [0.4012, 0.4311] |
| convnext_tiny field+target [allsub, gray_clip, ln=none, area=none] | primary | unclipped | 7680 | 31.6 | 0.4218 [0.4070, 0.4362] | [0.4072, 0.4364] | [0.4066, 0.4306] | [0.4073, 0.4379] |
| convnext_tiny field+target [v1, gray_clip, ln=none, area=none] | comparison | unclipped | 7680 | 10 | 0.4158 [0.3998, 0.4318] | [0.4002, 0.4316] | [0.3932, 0.4297] | [0.4012, 0.4311] |
| resnet18 field+target [allsub, gray_clip, ln=none, area=logN] | primary | clipped | 5121 | 31.6 | 0.4275 [0.4146, 0.4399] | [0.4146, 0.4394] | [0.4071, 0.4414] | [0.4154, 0.4411] |
| resnet18 field+target [v1, gray_clip, ln=none, area=logN] | comparison | clipped | 5121 | 10 | 0.4247 [0.4093, 0.4395] | [0.4105, 0.4388] | [0.4032, 0.4355] | [0.4121, 0.4381] |
| resnet18 field+target [allsub, gray_clip, ln=none, area=logN] | primary | unclipped | 5121 | 31.6 | 0.4275 [0.4146, 0.4399] | [0.4146, 0.4394] | [0.4071, 0.4414] | [0.4154, 0.4411] |
| resnet18 field+target [v1, gray_clip, ln=none, area=logN] | comparison | unclipped | 5121 | 10 | 0.4263 [0.4100, 0.4421] | [0.4117, 0.4413] | [0.4032, 0.4383] | [0.4135, 0.4396] |
| resnet18 field+target [allsub, gray_clip, ln=none, area=none] | primary | clipped | 5120 | 31.6 | 0.4276 [0.4147, 0.4400] | [0.4147, 0.4396] | [0.4073, 0.4414] | [0.4156, 0.4413] |
| resnet18 field+target [v1, gray_clip, ln=none, area=none] | comparison | clipped | 5120 | 10 | 0.4248 [0.4093, 0.4396] | [0.4108, 0.4389] | [0.4033, 0.4356] | [0.4122, 0.4382] |
| resnet18 field+target [allsub, gray_clip, ln=none, area=none] | primary | unclipped | 5120 | 31.6 | 0.4276 [0.4147, 0.4400] | [0.4147, 0.4396] | [0.4073, 0.4414] | [0.4156, 0.4413] |
| resnet18 field+target [v1, gray_clip, ln=none, area=none] | comparison | unclipped | 5120 | 10 | 0.4264 [0.4101, 0.4421] | [0.4119, 0.4414] | [0.4033, 0.4386] | [0.4136, 0.4397] |
| convnext_tiny field+target [allsub, gray_imagenet, ln=none, area=logN] | primary | clipped | 7681 | 31.6 | 0.4208 [0.4058, 0.4348] | [0.4057, 0.4355] | [0.4030, 0.4321] | [0.4061, 0.4369] |
| convnext_tiny field+target [v1, gray_imagenet, ln=none, area=logN] | comparison | clipped | 7681 | 10 | 0.4180 [0.4021, 0.4343] | [0.4021, 0.4336] | [0.3920, 0.4308] | [0.4014, 0.4354] |
| convnext_tiny field+target [allsub, gray_imagenet, ln=none, area=logN] | primary | unclipped | 7681 | 31.6 | 0.4208 [0.4058, 0.4348] | [0.4057, 0.4356] | [0.4030, 0.4321] | [0.4061, 0.4369] |
| convnext_tiny field+target [v1, gray_imagenet, ln=none, area=logN] | comparison | unclipped | 7681 | 10 | 0.4182 [0.4023, 0.4344] | [0.4023, 0.4337] | [0.3920, 0.4311] | [0.4016, 0.4357] |
| convnext_tiny field+target [allsub, gray_imagenet, ln=none, area=none] | primary | clipped | 7680 | 31.6 | 0.4208 [0.4057, 0.4348] | [0.4057, 0.4355] | [0.4030, 0.4321] | [0.4061, 0.4369] |
| convnext_tiny field+target [v1, gray_imagenet, ln=none, area=none] | comparison | clipped | 7680 | 10 | 0.4180 [0.4021, 0.4343] | [0.4021, 0.4336] | [0.3920, 0.4308] | [0.4013, 0.4354] |
| convnext_tiny field+target [allsub, gray_imagenet, ln=none, area=none] | primary | unclipped | 7680 | 31.6 | 0.4208 [0.4057, 0.4348] | [0.4057, 0.4355] | [0.4030, 0.4321] | [0.4061, 0.4369] |
| convnext_tiny field+target [v1, gray_imagenet, ln=none, area=none] | comparison | unclipped | 7680 | 10 | 0.4182 [0.4023, 0.4344] | [0.4023, 0.4337] | [0.3920, 0.4311] | [0.4016, 0.4357] |
| resnet18 field+target [allsub, gray_imagenet, ln=none, area=logN] | primary | clipped | 5121 | 10 | 0.4239 [0.4093, 0.4374] | [0.4091, 0.4375] | [0.4040, 0.4367] | [0.4100, 0.4384] |
| resnet18 field+target [v1, gray_imagenet, ln=none, area=logN] | comparison | clipped | 5121 | 10 | 0.4237 [0.4076, 0.4386] | [0.4097, 0.4373] | [0.4039, 0.4353] | [0.4097, 0.4377] |
| resnet18 field+target [allsub, gray_imagenet, ln=none, area=logN] | primary | unclipped | 5121 | 10 | 0.4241 [0.4094, 0.4379] | [0.4094, 0.4381] | [0.4040, 0.4367] | [0.4102, 0.4388] |
| resnet18 field+target [v1, gray_imagenet, ln=none, area=logN] | comparison | unclipped | 5121 | 100* | 0.8946 [0.4338, 1.4126] | [0.4336, 1.4080] | [0.4386, 1.3372] | [0.4329, 1.4995] |
| resnet18 field+target [allsub, gray_imagenet, ln=none, area=none] | primary | clipped | 5120 | 10 | 0.4241 [0.4092, 0.4375] | [0.4095, 0.4378] | [0.4042, 0.4367] | [0.4103, 0.4388] |
| resnet18 field+target [v1, gray_imagenet, ln=none, area=none] | comparison | clipped | 5120 | 10 | 0.4237 [0.4076, 0.4385] | [0.4098, 0.4373] | [0.4040, 0.4352] | [0.4098, 0.4376] |
| resnet18 field+target [allsub, gray_imagenet, ln=none, area=none] | primary | unclipped | 5120 | 10 | 0.4243 [0.4096, 0.4379] | [0.4095, 0.4383] | [0.4042, 0.4367] | [0.4104, 0.4391] |
| resnet18 field+target [v1, gray_imagenet, ln=none, area=none] | comparison | unclipped | 5120 | 100* | 0.8958 [0.4338, 1.4149] | [0.4336, 1.4103] | [0.4387, 1.3392] | [0.4329, 1.5019] |
| convnext_tiny field+target [allsub, rgb2, ln=none, area=logN] | primary | clipped | 3073 | 31.6 | 0.4201 [0.4063, 0.4337] | [0.4068, 0.4339] | [0.4004, 0.4309] | [0.4052, 0.4359] |
| convnext_tiny field+target [v1, rgb2, ln=none, area=logN] | comparison | clipped | 3073 | 10 | 0.4191 [0.4041, 0.4341] | [0.4047, 0.4338] | [0.3965, 0.4320] | [0.4050, 0.4338] |
| convnext_tiny field+target [allsub, rgb2, ln=none, area=logN] | primary | unclipped | 3073 | 31.6 | 0.4201 [0.4063, 0.4337] | [0.4068, 0.4339] | [0.4004, 0.4309] | [0.4052, 0.4359] |
| convnext_tiny field+target [v1, rgb2, ln=none, area=logN] | comparison | unclipped | 3073 | 10 | 0.4191 [0.4042, 0.4341] | [0.4048, 0.4338] | [0.3965, 0.4320] | [0.4050, 0.4338] |
| convnext_tiny field+target [allsub, rgb2, ln=none, area=none] | primary | clipped | 3072 | 31.6 | 0.4201 [0.4063, 0.4337] | [0.4068, 0.4339] | [0.4004, 0.4308] | [0.4052, 0.4360] |
| convnext_tiny field+target [v1, rgb2, ln=none, area=none] | comparison | clipped | 3072 | 10 | 0.4191 [0.4041, 0.4341] | [0.4048, 0.4337] | [0.3966, 0.4319] | [0.4050, 0.4338] |
| convnext_tiny field+target [allsub, rgb2, ln=none, area=none] | primary | unclipped | 3072 | 31.6 | 0.4201 [0.4063, 0.4337] | [0.4068, 0.4339] | [0.4004, 0.4308] | [0.4052, 0.4360] |
| convnext_tiny field+target [v1, rgb2, ln=none, area=none] | comparison | unclipped | 3072 | 10 | 0.4191 [0.4042, 0.4342] | [0.4048, 0.4338] | [0.3966, 0.4319] | [0.4050, 0.4338] |
| resnet18 field+target [allsub, rgb2, ln=none, area=logN] | primary | clipped | 2049 | 10 | 0.4266 [0.4133, 0.4400] | [0.4134, 0.4394] | [0.4140, 0.4376] | [0.4141, 0.4405] |
| resnet18 field+target [v1, rgb2, ln=none, area=logN] | comparison | clipped | 2049 | 10 | 0.4284 [0.4151, 0.4406] | [0.4157, 0.4404] | [0.4106, 0.4388] | [0.4177, 0.4402] |
| resnet18 field+target [allsub, rgb2, ln=none, area=logN] | primary | unclipped | 2049 | 10 | 0.4266 [0.4133, 0.4400] | [0.4134, 0.4394] | [0.4140, 0.4376] | [0.4141, 0.4405] |
| resnet18 field+target [v1, rgb2, ln=none, area=logN] | comparison | unclipped | 2049 | 10 | 0.4284 [0.4151, 0.4406] | [0.4157, 0.4404] | [0.4106, 0.4388] | [0.4177, 0.4402] |
| resnet18 field+target [allsub, rgb2, ln=none, area=none] | primary | clipped | 2048 | 10 | 0.4270 [0.4137, 0.4403] | [0.4140, 0.4399] | [0.4145, 0.4378] | [0.4144, 0.4410] |
| resnet18 field+target [v1, rgb2, ln=none, area=none] | comparison | clipped | 2048 | 10 | 0.4286 [0.4152, 0.4408] | [0.4159, 0.4405] | [0.4109, 0.4387] | [0.4181, 0.4403] |
| resnet18 field+target [allsub, rgb2, ln=none, area=none] | primary | unclipped | 2048 | 10 | 0.4270 [0.4137, 0.4403] | [0.4140, 0.4399] | [0.4145, 0.4378] | [0.4144, 0.4410] |
| resnet18 field+target [v1, rgb2, ln=none, area=none] | comparison | unclipped | 2048 | 10 | 0.4286 [0.4152, 0.4408] | [0.4159, 0.4405] | [0.4109, 0.4387] | [0.4181, 0.4403] |
| convnext_tiny field+target [allsub, rgb2_clip, ln=none, area=logN] | primary | clipped | 3073 | 10 | 0.4210 [0.4061, 0.4360] | [0.4064, 0.4357] | [0.4011, 0.4339] | [0.4048, 0.4392] |
| convnext_tiny field+target [v1, rgb2_clip, ln=none, area=logN] | comparison | clipped | 3073 | 10 | 0.4198 [0.4046, 0.4350] | [0.4053, 0.4348] | [0.3989, 0.4317] | [0.4055, 0.4340] |
| convnext_tiny field+target [allsub, rgb2_clip, ln=none, area=logN] | primary | unclipped | 3073 | 10 | 0.4210 [0.4061, 0.4360] | [0.4064, 0.4357] | [0.4011, 0.4339] | [0.4048, 0.4392] |
| convnext_tiny field+target [v1, rgb2_clip, ln=none, area=logN] | comparison | unclipped | 3073 | 10 | 0.4199 [0.4047, 0.4351] | [0.4054, 0.4349] | [0.3989, 0.4317] | [0.4055, 0.4341] |
| convnext_tiny field+target [allsub, rgb2_clip, ln=none, area=none] | primary | clipped | 3072 | 10 | 0.4210 [0.4060, 0.4360] | [0.4063, 0.4357] | [0.4011, 0.4338] | [0.4047, 0.4393] |
| convnext_tiny field+target [v1, rgb2_clip, ln=none, area=none] | comparison | clipped | 3072 | 10 | 0.4198 [0.4047, 0.4350] | [0.4053, 0.4348] | [0.3989, 0.4315] | [0.4054, 0.4341] |
| convnext_tiny field+target [allsub, rgb2_clip, ln=none, area=none] | primary | unclipped | 3072 | 10 | 0.4210 [0.4060, 0.4360] | [0.4063, 0.4357] | [0.4011, 0.4338] | [0.4047, 0.4393] |
| convnext_tiny field+target [v1, rgb2_clip, ln=none, area=none] | comparison | unclipped | 3072 | 10 | 0.4199 [0.4048, 0.4350] | [0.4054, 0.4349] | [0.3989, 0.4315] | [0.4055, 0.4342] |
| resnet18 field+target [allsub, rgb2_clip, ln=none, area=logN] | primary | clipped | 2049 | 10 | 0.4294 [0.4162, 0.4426] | [0.4164, 0.4416] | [0.4174, 0.4386] | [0.4172, 0.4430] |
| resnet18 field+target [v1, rgb2_clip, ln=none, area=logN] | comparison | clipped | 2049 | 10 | 0.4300 [0.4167, 0.4430] | [0.4168, 0.4425] | [0.4141, 0.4390] | [0.4191, 0.4413] |
| resnet18 field+target [allsub, rgb2_clip, ln=none, area=logN] | primary | unclipped | 2049 | 10 | 0.4294 [0.4162, 0.4426] | [0.4164, 0.4416] | [0.4174, 0.4386] | [0.4172, 0.4430] |
| resnet18 field+target [v1, rgb2_clip, ln=none, area=logN] | comparison | unclipped | 2049 | 10 | 0.4300 [0.4167, 0.4430] | [0.4168, 0.4425] | [0.4141, 0.4390] | [0.4191, 0.4413] |
| resnet18 field+target [allsub, rgb2_clip, ln=none, area=none] | primary | clipped | 2048 | 10 | 0.4298 [0.4166, 0.4431] | [0.4169, 0.4421] | [0.4180, 0.4388] | [0.4174, 0.4435] |
| resnet18 field+target [v1, rgb2_clip, ln=none, area=none] | comparison | clipped | 2048 | 10 | 0.4303 [0.4172, 0.4432] | [0.4169, 0.4427] | [0.4145, 0.4390] | [0.4194, 0.4416] |
| resnet18 field+target [allsub, rgb2_clip, ln=none, area=none] | primary | unclipped | 2048 | 10 | 0.4298 [0.4166, 0.4431] | [0.4169, 0.4421] | [0.4180, 0.4388] | [0.4174, 0.4435] |
| resnet18 field+target [v1, rgb2_clip, ln=none, area=none] | comparison | unclipped | 2048 | 10 | 0.4303 [0.4172, 0.4432] | [0.4169, 0.4427] | [0.4145, 0.4390] | [0.4194, 0.4416] |
| convnext_tiny field+target [allsub, rgb2_imagenet, ln=none, area=logN] | primary | clipped | 3073 | 31.6 | 0.4198 [0.4061, 0.4330] | [0.4061, 0.4331] | [0.4017, 0.4288] | [0.4058, 0.4348] |
| convnext_tiny field+target [v1, rgb2_imagenet, ln=none, area=logN] | comparison | clipped | 3073 | 10 | 0.4165 [0.4004, 0.4328] | [0.4008, 0.4316] | [0.3884, 0.4303] | [0.4002, 0.4327] |
| convnext_tiny field+target [allsub, rgb2_imagenet, ln=none, area=logN] | primary | unclipped | 3073 | 31.6 | 0.4198 [0.4061, 0.4330] | [0.4061, 0.4331] | [0.4017, 0.4288] | [0.4058, 0.4348] |
| convnext_tiny field+target [v1, rgb2_imagenet, ln=none, area=logN] | comparison | unclipped | 3073 | 10 | 0.4165 [0.4004, 0.4328] | [0.4008, 0.4316] | [0.3884, 0.4303] | [0.4002, 0.4327] |
| convnext_tiny field+target [allsub, rgb2_imagenet, ln=none, area=none] | primary | clipped | 3072 | 31.6 | 0.4198 [0.4061, 0.4330] | [0.4061, 0.4332] | [0.4017, 0.4288] | [0.4057, 0.4348] |
| convnext_tiny field+target [v1, rgb2_imagenet, ln=none, area=none] | comparison | clipped | 3072 | 10 | 0.4165 [0.4004, 0.4328] | [0.4009, 0.4315] | [0.3884, 0.4303] | [0.4002, 0.4327] |
| convnext_tiny field+target [allsub, rgb2_imagenet, ln=none, area=none] | primary | unclipped | 3072 | 31.6 | 0.4198 [0.4061, 0.4330] | [0.4061, 0.4332] | [0.4017, 0.4288] | [0.4057, 0.4348] |
| convnext_tiny field+target [v1, rgb2_imagenet, ln=none, area=none] | comparison | unclipped | 3072 | 10 | 0.4165 [0.4004, 0.4328] | [0.4009, 0.4315] | [0.3884, 0.4303] | [0.4002, 0.4327] |
| resnet18 field+target [allsub, rgb2_imagenet, ln=none, area=logN] | primary | clipped | 2049 | 10 | 0.4276 [0.4145, 0.4406] | [0.4146, 0.4401] | [0.4153, 0.4388] | [0.4147, 0.4421] |
| resnet18 field+target [v1, rgb2_imagenet, ln=none, area=logN] | comparison | clipped | 2049 | 10 | 0.4269 [0.4123, 0.4408] | [0.4132, 0.4402] | [0.4095, 0.4382] | [0.4137, 0.4410] |
| resnet18 field+target [allsub, rgb2_imagenet, ln=none, area=logN] | primary | unclipped | 2049 | 10 | 0.4276 [0.4145, 0.4406] | [0.4146, 0.4401] | [0.4153, 0.4388] | [0.4147, 0.4421] |
| resnet18 field+target [v1, rgb2_imagenet, ln=none, area=logN] | comparison | unclipped | 2049 | 10 | 0.4269 [0.4123, 0.4408] | [0.4132, 0.4403] | [0.4096, 0.4382] | [0.4137, 0.4410] |
| resnet18 field+target [allsub, rgb2_imagenet, ln=none, area=none] | primary | clipped | 2048 | 10 | 0.4280 [0.4149, 0.4409] | [0.4152, 0.4405] | [0.4158, 0.4390] | [0.4152, 0.4425] |
| resnet18 field+target [v1, rgb2_imagenet, ln=none, area=none] | comparison | clipped | 2048 | 10 | 0.4271 [0.4126, 0.4409] | [0.4135, 0.4405] | [0.4098, 0.4382] | [0.4140, 0.4412] |
| resnet18 field+target [allsub, rgb2_imagenet, ln=none, area=none] | primary | unclipped | 2048 | 10 | 0.4280 [0.4149, 0.4409] | [0.4152, 0.4405] | [0.4158, 0.4390] | [0.4152, 0.4425] |
| resnet18 field+target [v1, rgb2_imagenet, ln=none, area=none] | comparison | unclipped | 2048 | 10 | 0.4271 [0.4126, 0.4409] | [0.4135, 0.4406] | [0.4098, 0.4382] | [0.4140, 0.4412] |
| area only (log N_ellipse) + logN | - | clipped | 1 | 0.316 | 0.4507 [0.4399, 0.4602] | [0.4405, 0.4613] | [0.4434, 0.4600] | [0.4418, 0.4600] |
| area only (log N_ellipse) + logN | - | unclipped | 1 | 0.316 | 0.4507 [0.4399, 0.4602] | [0.4405, 0.4613] | [0.4434, 0.4600] | [0.4418, 0.4600] |
| area only (log N_ellipse) + logN_free | - | clipped | 1 | 100* | 0.4515 [0.4389, 0.4627] | [0.4397, 0.4638] | [0.4425, 0.4629] | [0.4423, 0.4616] |
| area only (log N_ellipse) + logN_free | - | unclipped | 1 | 100* | 0.4515 [0.4389, 0.4627] | [0.4397, 0.4638] | [0.4425, 0.4629] | [0.4423, 0.4616] |
| brightness-only (ellipse + field) [allsub] | primary | clipped | 20 | 0.0001* | 0.4280 [0.4136, 0.4419] | [0.4130, 0.4414] | [0.4076, 0.4404] | [0.4152, 0.4418] |
| brightness-only (ellipse + field) [v1] | comparison | clipped | 20 | 0.01 | 0.4255 [0.4097, 0.4412] | [0.4101, 0.4399] | [0.4048, 0.4403] | [0.4135, 0.4383] |
| brightness-only (ellipse + field) [nosub] | comparison | clipped | 20 | 0.01 | 0.4262 [0.4108, 0.4410] | [0.4113, 0.4404] | [0.4060, 0.4471] | [0.4147, 0.4386] |
| brightness-only (ellipse + field) [allsub] | primary | unclipped | 20 | 0.0001* | 0.4288 [0.4139, 0.4423] | [0.4137, 0.4423] | [0.4076, 0.4422] | [0.4154, 0.4431] |
| brightness-only (ellipse + field) [v1] | comparison | unclipped | 20 | 0.01 | 0.4255 [0.4097, 0.4412] | [0.4101, 0.4399] | [0.4048, 0.4403] | [0.4135, 0.4383] |
| brightness-only (ellipse + field) [nosub] | comparison | unclipped | 20 | 0.01 | 0.4262 [0.4108, 0.4410] | [0.4113, 0.4404] | [0.4060, 0.4471] | [0.4147, 0.4386] |
| brightness-only (field only, ellipse-free) [allsub] + logN | primary | clipped | 11 | 0.00316 | 0.4312 [0.4167, 0.4451] | [0.4166, 0.4449] | [0.4132, 0.4450] | [0.4203, 0.4436] |
| brightness-only (field only, ellipse-free) [v1] + logN | comparison | clipped | 11 | 0.0001* | 0.4262 [0.4109, 0.4409] | [0.4111, 0.4407] | [0.4057, 0.4430] | [0.4145, 0.4387] |
| brightness-only (field only, ellipse-free) [nosub] + logN | comparison | clipped | 11 | 0.01 | 0.4295 [0.4148, 0.4434] | [0.4149, 0.4430] | [0.4111, 0.4506] | [0.4177, 0.4417] |
| brightness-only (field only, ellipse-free) [allsub] + logN | primary | unclipped | 11 | 0.00316 | 0.4312 [0.4167, 0.4451] | [0.4166, 0.4449] | [0.4132, 0.4450] | [0.4203, 0.4436] |
| brightness-only (field only, ellipse-free) [v1] + logN | comparison | unclipped | 11 | 0.0001* | 0.4264 [0.4110, 0.4411] | [0.4113, 0.4408] | [0.4057, 0.4435] | [0.4146, 0.4389] |
| brightness-only (field only, ellipse-free) [nosub] + logN | comparison | unclipped | 11 | 0.01 | 0.4295 [0.4148, 0.4434] | [0.4149, 0.4430] | [0.4111, 0.4506] | [0.4177, 0.4417] |
| brightness-only (field only, ellipse-free) [allsub] + logN_free | primary | clipped | 11 | 0.001 | 0.4312 [0.4167, 0.4450] | [0.4165, 0.4450] | [0.4131, 0.4449] | [0.4203, 0.4437] |
| brightness-only (field only, ellipse-free) [v1] + logN_free | comparison | clipped | 11 | 0.0001* | 0.4262 [0.4109, 0.4409] | [0.4111, 0.4407] | [0.4057, 0.4431] | [0.4145, 0.4387] |
| brightness-only (field only, ellipse-free) [nosub] + logN_free | comparison | clipped | 11 | 0.00316 | 0.4296 [0.4147, 0.4436] | [0.4150, 0.4435] | [0.4111, 0.4505] | [0.4175, 0.4420] |
| brightness-only (field only, ellipse-free) [allsub] + logN_free | primary | unclipped | 11 | 0.001 | 0.4312 [0.4167, 0.4450] | [0.4165, 0.4450] | [0.4131, 0.4449] | [0.4203, 0.4437] |
| brightness-only (field only, ellipse-free) [v1] + logN_free | comparison | unclipped | 11 | 0.0001* | 0.4264 [0.4110, 0.4411] | [0.4113, 0.4408] | [0.4057, 0.4435] | [0.4147, 0.4389] |
| brightness-only (field only, ellipse-free) [nosub] + logN_free | comparison | unclipped | 11 | 0.00316 | 0.4296 [0.4147, 0.4436] | [0.4150, 0.4435] | [0.4111, 0.4505] | [0.4175, 0.4420] |
| brightness-only (field only, ellipse-free) [allsub] | primary | clipped | 10 | 0.001 | 0.4374 [0.4243, 0.4500] | [0.4247, 0.4494] | [0.4196, 0.4479] | [0.4258, 0.4491] |
| brightness-only (field only, ellipse-free) [v1] | comparison | clipped | 10 | 0.000316 | 0.4336 [0.4195, 0.4473] | [0.4203, 0.4461] | [0.4124, 0.4466] | [0.4212, 0.4459] |
| brightness-only (field only, ellipse-free) [nosub] | comparison | clipped | 10 | 0.001 | 0.4365 [0.4229, 0.4498] | [0.4234, 0.4482] | [0.4175, 0.4535] | [0.4240, 0.4495] |
| brightness-only (field only, ellipse-free) [allsub] | primary | unclipped | 10 | 0.001 | 0.4374 [0.4243, 0.4500] | [0.4247, 0.4494] | [0.4196, 0.4479] | [0.4258, 0.4491] |
| brightness-only (field only, ellipse-free) [v1] | comparison | unclipped | 10 | 0.000316 | 0.4341 [0.4198, 0.4475] | [0.4209, 0.4468] | [0.4124, 0.4478] | [0.4217, 0.4466] |
| brightness-only (field only, ellipse-free) [nosub] | comparison | unclipped | 10 | 0.001 | 0.4368 [0.4232, 0.4498] | [0.4237, 0.4485] | [0.4175, 0.4543] | [0.4244, 0.4500] |

### Sample B, buffer 1 arcmin, task presence (validation clumps 2,759; training 10,847)

| configuration | role | mode | features | penalty | log_loss [95% CI, cluster bootstrap] | iid CI | tile CI | block CI |
|---|---|---|---:|---:|---|---|---|---|
| constant | - | - | - | - | 0.5115 [0.4914, 0.5317] | [0.4926, 0.5313] | [0.4835, 0.5487] | [0.4770, 0.5461] |
| convnext_tiny field+target [allsub, gray, ln=none, area=none] | primary | - | 7680 | 1 | 0.4392 [0.4188, 0.4587] | [0.4193, 0.4599] | [0.4167, 0.4738] | [0.4065, 0.4680] |
| convnext_tiny field+target [v1, gray, ln=none, area=none] | comparison | - | 7680 | 1 | 0.4372 [0.4178, 0.4566] | [0.4174, 0.4578] | [0.4146, 0.4712] | [0.4036, 0.4658] |
| convnext_tiny field+target [nosub, gray, ln=none, area=none] | comparison | - | 7680 | 0.316 | 0.4398 [0.4190, 0.4612] | [0.4193, 0.4604] | [0.4182, 0.4731] | [0.4068, 0.4697] |
| resnet18 field+target [allsub, gray, ln=none, area=none] | primary | - | 5120 | 1 | 0.4467 [0.4280, 0.4653] | [0.4287, 0.4668] | [0.4174, 0.4840] | [0.4152, 0.4752] |
| resnet18 field+target [v1, gray, ln=none, area=none] | comparison | - | 5120 | 1 | 0.4447 [0.4257, 0.4638] | [0.4262, 0.4640] | [0.4238, 0.4749] | [0.4127, 0.4736] |
| resnet18 field+target [nosub, gray, ln=none, area=none] | comparison | - | 5120 | 1 | 0.4453 [0.4261, 0.4650] | [0.4269, 0.4648] | [0.4289, 0.4702] | [0.4120, 0.4748] |
| brightness-only (ellipse + field) [allsub] | primary | - | 20 | 0.00316 | 0.4659 [0.4480, 0.4855] | [0.4471, 0.4866] | [0.4451, 0.4981] | [0.4353, 0.4933] |
| brightness-only (ellipse + field) [v1] | comparison | - | 20 | 0.0001* | 0.4358 [0.4151, 0.4570] | [0.4153, 0.4592] | [0.4156, 0.4668] | [0.4043, 0.4643] |
| brightness-only (ellipse + field) [nosub] | comparison | - | 20 | 0.0001* | 0.4394 [0.4176, 0.4618] | [0.4188, 0.4619] | [0.4185, 0.4717] | [0.4076, 0.4680] |
| brightness-only (field only, ellipse-free) [allsub] | primary | - | 10 | 0.00316 | 0.4806 [0.4630, 0.4987] | [0.4632, 0.4983] | [0.4587, 0.5121] | [0.4476, 0.5102] |
| brightness-only (field only, ellipse-free) [v1] | comparison | - | 10 | 0.0001* | 0.4578 [0.4365, 0.4781] | [0.4372, 0.4802] | [0.4382, 0.4880] | [0.4252, 0.4871] |
| brightness-only (field only, ellipse-free) [nosub] | comparison | - | 10 | 0.0001* | 0.4592 [0.4372, 0.4804] | [0.4386, 0.4816] | [0.4389, 0.4903] | [0.4273, 0.4874] |

### Sample B, buffer 1 arcmin, task binary_class (validation clumps 569; training 2,295)

| configuration | role | mode | features | penalty | log_loss [95% CI, cluster bootstrap] | iid CI | tile CI | block CI |
|---|---|---|---:|---:|---|---|---|---|
| constant | - | - | - | - | 0.6649 [0.6531, 0.6785] | [0.6524, 0.6775] | [0.6555, 0.6767] | [0.6512, 0.6804] |
| convnext_tiny field+target [allsub, gray, ln=none, area=none] | primary | - | 7680 | 3.16 | 0.5612 [0.5259, 0.5990] | [0.5257, 0.5967] | [0.5120, 0.6007] | [0.5252, 0.6023] |
| convnext_tiny field+target [v1, gray, ln=none, area=none] | comparison | - | 7680 | 1 | 0.5519 [0.5125, 0.5913] | [0.5126, 0.5921] | [0.4903, 0.5948] | [0.5143, 0.5920] |
| convnext_tiny field+target [nosub, gray, ln=none, area=none] | comparison | - | 7680 | 1 | 0.5495 [0.5131, 0.5867] | [0.5103, 0.5888] | [0.4934, 0.5862] | [0.5109, 0.5901] |
| resnet18 field+target [allsub, gray, ln=none, area=none] | primary | - | 5120 | 3.16 | 0.5709 [0.5409, 0.6020] | [0.5415, 0.6013] | [0.5132, 0.6070] | [0.5405, 0.6051] |
| resnet18 field+target [v1, gray, ln=none, area=none] | comparison | - | 5120 | 1 | 0.5630 [0.5277, 0.6006] | [0.5298, 0.5996] | [0.4997, 0.5957] | [0.5273, 0.6012] |
| resnet18 field+target [nosub, gray, ln=none, area=none] | comparison | - | 5120 | 1 | 0.5596 [0.5234, 0.5984] | [0.5243, 0.5955] | [0.4971, 0.5920] | [0.5230, 0.5974] |
| brightness-only (ellipse + field) [allsub] | primary | - | 20 | 0.00316 | 0.5709 [0.5373, 0.6055] | [0.5381, 0.6024] | [0.5100, 0.6127] | [0.5365, 0.6063] |
| brightness-only (ellipse + field) [v1] | comparison | - | 20 | 0.001 | 0.5663 [0.5308, 0.6058] | [0.5316, 0.6025] | [0.5042, 0.6149] | [0.5319, 0.6019] |
| brightness-only (ellipse + field) [nosub] | comparison | - | 20 | 0.000316 | 0.5704 [0.5355, 0.6081] | [0.5347, 0.6055] | [0.5050, 0.6356] | [0.5388, 0.6031] |
| brightness-only (field only, ellipse-free) [allsub] | primary | - | 10 | 0.0001* | 0.6046 [0.5754, 0.6333] | [0.5775, 0.6322] | [0.5488, 0.6335] | [0.5733, 0.6362] |
| brightness-only (field only, ellipse-free) [v1] | comparison | - | 10 | 0.0001* | 0.5917 [0.5615, 0.6222] | [0.5633, 0.6206] | [0.5317, 0.6254] | [0.5622, 0.6241] |
| brightness-only (field only, ellipse-free) [nosub] | comparison | - | 10 | 0.0001* | 0.5954 [0.5671, 0.6236] | [0.5677, 0.6252] | [0.5371, 0.6362] | [0.5647, 0.6253] |

### Sample B, buffer 1 arcmin, task mean_class (validation clumps 569; training 2,295)

| configuration | role | mode | features | penalty | rmse [95% CI, cluster bootstrap] | iid CI | tile CI | block CI |
|---|---|---|---:|---:|---|---|---|---|
| constant | - | clipped | - | - | 0.4616 [0.4534, 0.4689] | [0.4539, 0.4697] | [0.4591, 0.4667] | [0.4532, 0.4716] |
| convnext_tiny field+target [allsub, gray, ln=none, area=none] | primary | clipped | 7680 | 31.6 | 0.4212 [0.4066, 0.4360] | [0.4058, 0.4366] | [0.4037, 0.4314] | [0.4068, 0.4376] |
| convnext_tiny field+target [v1, gray, ln=none, area=none] | comparison | clipped | 7680 | 3.16 | 0.4151 [0.3983, 0.4322] | [0.3990, 0.4316] | [0.3907, 0.4290] | [0.3995, 0.4319] |
| convnext_tiny field+target [nosub, gray, ln=none, area=none] | comparison | clipped | 7680 | 3.16 | 0.4127 [0.3961, 0.4292] | [0.3967, 0.4292] | [0.3879, 0.4256] | [0.3958, 0.4301] |
| convnext_tiny field+target [allsub, gray, ln=none, area=none] | primary | unclipped | 7680 | 31.6 | 0.4212 [0.4066, 0.4360] | [0.4058, 0.4366] | [0.4037, 0.4314] | [0.4068, 0.4376] |
| convnext_tiny field+target [v1, gray, ln=none, area=none] | comparison | unclipped | 7680 | 10 | 0.4154 [0.3995, 0.4318] | [0.4003, 0.4309] | [0.3906, 0.4292] | [0.4001, 0.4311] |
| convnext_tiny field+target [nosub, gray, ln=none, area=none] | comparison | unclipped | 7680 | 3.16 | 0.4132 [0.3969, 0.4292] | [0.3975, 0.4297] | [0.3879, 0.4264] | [0.3962, 0.4308] |
| resnet18 field+target [allsub, gray, ln=none, area=none] | primary | clipped | 5120 | 31.6 | 0.4266 [0.4139, 0.4391] | [0.4139, 0.4384] | [0.4079, 0.4395] | [0.4143, 0.4398] |
| resnet18 field+target [v1, gray, ln=none, area=none] | comparison | clipped | 5120 | 10 | 0.4238 [0.4091, 0.4381] | [0.4105, 0.4374] | [0.4008, 0.4369] | [0.4105, 0.4376] |
| resnet18 field+target [nosub, gray, ln=none, area=none] | comparison | clipped | 5120 | 10 | 0.4193 [0.4048, 0.4334] | [0.4056, 0.4329] | [0.3940, 0.4318] | [0.4057, 0.4330] |
| resnet18 field+target [allsub, gray, ln=none, area=none] | primary | unclipped | 5120 | 31.6 | 0.4266 [0.4139, 0.4391] | [0.4139, 0.4384] | [0.4079, 0.4395] | [0.4143, 0.4398] |
| resnet18 field+target [v1, gray, ln=none, area=none] | comparison | unclipped | 5120 | 10 | 0.4250 [0.4098, 0.4394] | [0.4114, 0.4387] | [0.4009, 0.4397] | [0.4116, 0.4393] |
| resnet18 field+target [nosub, gray, ln=none, area=none] | comparison | unclipped | 5120 | 31.6 | 0.4233 [0.4095, 0.4355] | [0.4108, 0.4352] | [0.4053, 0.4331] | [0.4120, 0.4363] |
| brightness-only (ellipse + field) [allsub] | primary | clipped | 20 | 0.0001* | 0.4280 [0.4136, 0.4419] | [0.4130, 0.4414] | [0.4077, 0.4404] | [0.4152, 0.4417] |
| brightness-only (ellipse + field) [v1] | comparison | clipped | 20 | 0.01 | 0.4254 [0.4097, 0.4411] | [0.4099, 0.4398] | [0.4048, 0.4403] | [0.4134, 0.4382] |
| brightness-only (ellipse + field) [nosub] | comparison | clipped | 20 | 0.01 | 0.4261 [0.4107, 0.4408] | [0.4112, 0.4402] | [0.4056, 0.4470] | [0.4147, 0.4385] |
| brightness-only (ellipse + field) [allsub] | primary | unclipped | 20 | 0.0001* | 0.4288 [0.4138, 0.4422] | [0.4138, 0.4423] | [0.4077, 0.4422] | [0.4154, 0.4431] |
| brightness-only (ellipse + field) [v1] | comparison | unclipped | 20 | 0.01 | 0.4255 [0.4097, 0.4411] | [0.4099, 0.4398] | [0.4048, 0.4403] | [0.4134, 0.4382] |
| brightness-only (ellipse + field) [nosub] | comparison | unclipped | 20 | 0.01 | 0.4261 [0.4107, 0.4408] | [0.4112, 0.4402] | [0.4056, 0.4470] | [0.4147, 0.4385] |
| brightness-only (field only, ellipse-free) [allsub] | primary | clipped | 10 | 0.001 | 0.4374 [0.4243, 0.4500] | [0.4247, 0.4493] | [0.4197, 0.4479] | [0.4258, 0.4491] |
| brightness-only (field only, ellipse-free) [v1] | comparison | clipped | 10 | 0.000316 | 0.4335 [0.4195, 0.4473] | [0.4203, 0.4460] | [0.4124, 0.4466] | [0.4211, 0.4458] |
| brightness-only (field only, ellipse-free) [nosub] | comparison | clipped | 10 | 0.001 | 0.4365 [0.4229, 0.4496] | [0.4234, 0.4481] | [0.4176, 0.4536] | [0.4240, 0.4494] |
| brightness-only (field only, ellipse-free) [allsub] | primary | unclipped | 10 | 0.001 | 0.4374 [0.4243, 0.4500] | [0.4247, 0.4493] | [0.4197, 0.4479] | [0.4258, 0.4491] |
| brightness-only (field only, ellipse-free) [v1] | comparison | unclipped | 10 | 0.000316 | 0.4341 [0.4197, 0.4475] | [0.4208, 0.4467] | [0.4124, 0.4478] | [0.4217, 0.4466] |
| brightness-only (field only, ellipse-free) [nosub] | comparison | unclipped | 10 | 0.001 | 0.4368 [0.4232, 0.4498] | [0.4237, 0.4484] | [0.4176, 0.4543] | [0.4243, 0.4499] |

### Sample B, buffer 5 arcmin, task presence (validation clumps 2,759; training 10,794)

| configuration | role | mode | features | penalty | log_loss [95% CI, cluster bootstrap] | iid CI | tile CI | block CI |
|---|---|---|---:|---:|---|---|---|---|
| constant | - | - | - | - | 0.5114 [0.4913, 0.5317] | [0.4925, 0.5313] | [0.4834, 0.5488] | [0.4769, 0.5463] |
| convnext_tiny field+target [allsub, gray, ln=none, area=none] | primary | - | 7680 | 1 | 0.4387 [0.4182, 0.4582] | [0.4187, 0.4593] | [0.4161, 0.4735] | [0.4060, 0.4679] |
| convnext_tiny field+target [v1, gray, ln=none, area=none] | comparison | - | 7680 | 1 | 0.4368 [0.4174, 0.4561] | [0.4169, 0.4576] | [0.4139, 0.4709] | [0.4032, 0.4656] |
| convnext_tiny field+target [nosub, gray, ln=none, area=none] | comparison | - | 7680 | 0.316 | 0.4395 [0.4185, 0.4609] | [0.4190, 0.4599] | [0.4179, 0.4727] | [0.4065, 0.4692] |
| resnet18 field+target [allsub, gray, ln=none, area=none] | primary | - | 5120 | 1 | 0.4466 [0.4279, 0.4654] | [0.4285, 0.4668] | [0.4168, 0.4844] | [0.4149, 0.4751] |
| resnet18 field+target [v1, gray, ln=none, area=none] | comparison | - | 5120 | 1 | 0.4446 [0.4255, 0.4637] | [0.4261, 0.4640] | [0.4236, 0.4750] | [0.4125, 0.4736] |
| resnet18 field+target [nosub, gray, ln=none, area=none] | comparison | - | 5120 | 1 | 0.4454 [0.4261, 0.4651] | [0.4269, 0.4650] | [0.4290, 0.4704] | [0.4120, 0.4749] |
| brightness-only (ellipse + field) [allsub] | primary | - | 20 | 0.00316 | 0.4658 [0.4476, 0.4854] | [0.4468, 0.4865] | [0.4448, 0.4980] | [0.4350, 0.4933] |
| brightness-only (ellipse + field) [v1] | comparison | - | 20 | 0.0001* | 0.4356 [0.4148, 0.4570] | [0.4152, 0.4592] | [0.4155, 0.4667] | [0.4042, 0.4643] |
| brightness-only (ellipse + field) [nosub] | comparison | - | 20 | 0.0001* | 0.4395 [0.4175, 0.4620] | [0.4189, 0.4621] | [0.4185, 0.4719] | [0.4076, 0.4681] |
| brightness-only (field only, ellipse-free) [allsub] | primary | - | 10 | 0.001 | 0.4804 [0.4629, 0.4991] | [0.4634, 0.4982] | [0.4592, 0.5122] | [0.4472, 0.5101] |
| brightness-only (field only, ellipse-free) [v1] | comparison | - | 10 | 0.0001* | 0.4579 [0.4365, 0.4782] | [0.4372, 0.4802] | [0.4383, 0.4881] | [0.4254, 0.4872] |
| brightness-only (field only, ellipse-free) [nosub] | comparison | - | 10 | 0.0001* | 0.4592 [0.4373, 0.4805] | [0.4386, 0.4817] | [0.4390, 0.4904] | [0.4273, 0.4876] |

### Sample B, buffer 5 arcmin, task binary_class (validation clumps 569; training 2,273)

| configuration | role | mode | features | penalty | log_loss [95% CI, cluster bootstrap] | iid CI | tile CI | block CI |
|---|---|---|---:|---:|---|---|---|---|
| constant | - | - | - | - | 0.6648 [0.6529, 0.6784] | [0.6521, 0.6774] | [0.6552, 0.6766] | [0.6509, 0.6804] |
| convnext_tiny field+target [allsub, gray, ln=none, area=none] | primary | - | 7680 | 3.16 | 0.5629 [0.5275, 0.6017] | [0.5263, 0.5991] | [0.5141, 0.6024] | [0.5257, 0.6048] |
| convnext_tiny field+target [v1, gray, ln=none, area=none] | comparison | - | 7680 | 1 | 0.5538 [0.5144, 0.5936] | [0.5148, 0.5940] | [0.4908, 0.5968] | [0.5156, 0.5943] |
| convnext_tiny field+target [nosub, gray, ln=none, area=none] | comparison | - | 7680 | 1 | 0.5508 [0.5141, 0.5880] | [0.5114, 0.5900] | [0.4928, 0.5875] | [0.5116, 0.5910] |
| resnet18 field+target [allsub, gray, ln=none, area=none] | primary | - | 5120 | 3.16 | 0.5714 [0.5408, 0.6026] | [0.5417, 0.6022] | [0.5124, 0.6065] | [0.5398, 0.6054] |
| resnet18 field+target [v1, gray, ln=none, area=none] | comparison | - | 5120 | 1 | 0.5640 [0.5284, 0.6024] | [0.5311, 0.6009] | [0.4995, 0.5974] | [0.5280, 0.6015] |
| resnet18 field+target [nosub, gray, ln=none, area=none] | comparison | - | 5120 | 1 | 0.5608 [0.5239, 0.6004] | [0.5252, 0.5964] | [0.4963, 0.5951] | [0.5238, 0.5984] |
| brightness-only (ellipse + field) [allsub] | primary | - | 20 | 0.00316 | 0.5711 [0.5374, 0.6064] | [0.5383, 0.6021] | [0.5095, 0.6134] | [0.5366, 0.6068] |
| brightness-only (ellipse + field) [v1] | comparison | - | 20 | 0.001 | 0.5662 [0.5306, 0.6059] | [0.5318, 0.6028] | [0.5039, 0.6155] | [0.5319, 0.6014] |
| brightness-only (ellipse + field) [nosub] | comparison | - | 20 | 0.001 | 0.5703 [0.5359, 0.6072] | [0.5350, 0.6049] | [0.5053, 0.6333] | [0.5390, 0.6020] |
| brightness-only (field only, ellipse-free) [allsub] | primary | - | 10 | 0.000316 | 0.6044 [0.5751, 0.6330] | [0.5768, 0.6323] | [0.5477, 0.6338] | [0.5734, 0.6362] |
| brightness-only (field only, ellipse-free) [v1] | comparison | - | 10 | 0.0001* | 0.5915 [0.5614, 0.6222] | [0.5628, 0.6208] | [0.5310, 0.6259] | [0.5618, 0.6240] |
| brightness-only (field only, ellipse-free) [nosub] | comparison | - | 10 | 0.0001* | 0.5953 [0.5668, 0.6239] | [0.5675, 0.6253] | [0.5363, 0.6366] | [0.5643, 0.6255] |

### Sample B, buffer 5 arcmin, task mean_class (validation clumps 569; training 2,273)

| configuration | role | mode | features | penalty | rmse [95% CI, cluster bootstrap] | iid CI | tile CI | block CI |
|---|---|---|---:|---:|---|---|---|---|
| constant | - | clipped | - | - | 0.4616 [0.4534, 0.4689] | [0.4538, 0.4696] | [0.4591, 0.4667] | [0.4531, 0.4715] |
| convnext_tiny field+target [allsub, gray, ln=none, area=none] | primary | clipped | 7680 | 31.6 | 0.4217 [0.4067, 0.4365] | [0.4062, 0.4370] | [0.4043, 0.4319] | [0.4071, 0.4382] |
| convnext_tiny field+target [v1, gray, ln=none, area=none] | comparison | clipped | 7680 | 3.16 | 0.4157 [0.3986, 0.4328] | [0.3999, 0.4322] | [0.3907, 0.4297] | [0.3998, 0.4326] |
| convnext_tiny field+target [nosub, gray, ln=none, area=none] | comparison | clipped | 7680 | 3.16 | 0.4129 [0.3955, 0.4291] | [0.3969, 0.4296] | [0.3875, 0.4263] | [0.3959, 0.4306] |
| convnext_tiny field+target [allsub, gray, ln=none, area=none] | primary | unclipped | 7680 | 31.6 | 0.4217 [0.4067, 0.4365] | [0.4062, 0.4370] | [0.4043, 0.4319] | [0.4071, 0.4382] |
| convnext_tiny field+target [v1, gray, ln=none, area=none] | comparison | unclipped | 7680 | 10 | 0.4159 [0.3998, 0.4325] | [0.4009, 0.4315] | [0.3908, 0.4299] | [0.4004, 0.4321] |
| convnext_tiny field+target [nosub, gray, ln=none, area=none] | comparison | unclipped | 7680 | 10 | 0.4134 [0.3973, 0.4293] | [0.3980, 0.4288] | [0.3863, 0.4268] | [0.3974, 0.4300] |
| resnet18 field+target [allsub, gray, ln=none, area=none] | primary | clipped | 5120 | 31.6 | 0.4268 [0.4141, 0.4392] | [0.4140, 0.4389] | [0.4076, 0.4395] | [0.4146, 0.4400] |
| resnet18 field+target [v1, gray, ln=none, area=none] | comparison | clipped | 5120 | 10 | 0.4242 [0.4094, 0.4385] | [0.4108, 0.4379] | [0.4006, 0.4375] | [0.4111, 0.4381] |
| resnet18 field+target [nosub, gray, ln=none, area=none] | comparison | clipped | 5120 | 10 | 0.4197 [0.4050, 0.4335] | [0.4059, 0.4333] | [0.3939, 0.4325] | [0.4063, 0.4336] |
| resnet18 field+target [allsub, gray, ln=none, area=none] | primary | unclipped | 5120 | 31.6 | 0.4268 [0.4141, 0.4392] | [0.4140, 0.4389] | [0.4076, 0.4395] | [0.4146, 0.4400] |
| resnet18 field+target [v1, gray, ln=none, area=none] | comparison | unclipped | 5120 | 10 | 0.4256 [0.4101, 0.4400] | [0.4119, 0.4393] | [0.4007, 0.4406] | [0.4123, 0.4400] |
| resnet18 field+target [nosub, gray, ln=none, area=none] | comparison | unclipped | 5120 | 31.6 | 0.4235 [0.4096, 0.4359] | [0.4107, 0.4355] | [0.4051, 0.4335] | [0.4121, 0.4364] |
| brightness-only (ellipse + field) [allsub] | primary | clipped | 20 | 0.000316 | 0.4283 [0.4138, 0.4422] | [0.4132, 0.4415] | [0.4076, 0.4408] | [0.4153, 0.4419] |
| brightness-only (ellipse + field) [v1] | comparison | clipped | 20 | 0.01 | 0.4254 [0.4095, 0.4410] | [0.4096, 0.4396] | [0.4046, 0.4404] | [0.4131, 0.4382] |
| brightness-only (ellipse + field) [nosub] | comparison | clipped | 20 | 0.01 | 0.4260 [0.4105, 0.4407] | [0.4111, 0.4400] | [0.4052, 0.4470] | [0.4145, 0.4384] |
| brightness-only (ellipse + field) [allsub] | primary | unclipped | 20 | 0.0001* | 0.4290 [0.4140, 0.4429] | [0.4138, 0.4425] | [0.4076, 0.4426] | [0.4155, 0.4434] |
| brightness-only (ellipse + field) [v1] | comparison | unclipped | 20 | 0.01 | 0.4254 [0.4095, 0.4410] | [0.4096, 0.4396] | [0.4046, 0.4404] | [0.4131, 0.4382] |
| brightness-only (ellipse + field) [nosub] | comparison | unclipped | 20 | 0.01 | 0.4260 [0.4105, 0.4407] | [0.4111, 0.4400] | [0.4052, 0.4470] | [0.4145, 0.4384] |
| brightness-only (field only, ellipse-free) [allsub] | primary | clipped | 10 | 0.00316 | 0.4374 [0.4242, 0.4502] | [0.4249, 0.4494] | [0.4197, 0.4482] | [0.4257, 0.4490] |
| brightness-only (field only, ellipse-free) [v1] | comparison | clipped | 10 | 0.000316 | 0.4334 [0.4195, 0.4472] | [0.4202, 0.4460] | [0.4121, 0.4467] | [0.4211, 0.4457] |
| brightness-only (field only, ellipse-free) [nosub] | comparison | clipped | 10 | 0.001 | 0.4365 [0.4228, 0.4497] | [0.4232, 0.4481] | [0.4173, 0.4537] | [0.4239, 0.4495] |
| brightness-only (field only, ellipse-free) [allsub] | primary | unclipped | 10 | 0.00316 | 0.4374 [0.4242, 0.4502] | [0.4249, 0.4494] | [0.4197, 0.4482] | [0.4257, 0.4490] |
| brightness-only (field only, ellipse-free) [v1] | comparison | unclipped | 10 | 0.000316 | 0.4340 [0.4197, 0.4474] | [0.4208, 0.4467] | [0.4121, 0.4479] | [0.4217, 0.4462] |
| brightness-only (field only, ellipse-free) [nosub] | comparison | unclipped | 10 | 0.001 | 0.4368 [0.4231, 0.4499] | [0.4235, 0.4485] | [0.4173, 0.4544] | [0.4243, 0.4499] |

`*` selected penalty at the first or last grid value (unreg = the unregularised option).  Intervals: 1,000 resamples; cluster = whole shared_entity_component_id clusters (primary), iid = clumps one by one (v1), tile = whole Hi-GAL tiles, block = whole sky cells.

### Side by side across background variants (primary `allsub`, comparisons `v1`, `nosub`; same architecture; diff = first variant minus second; negative = lower error / loss for the first variant)

| sample | buffer | task | mode | comparison | orientation | configuration | diff [95% CI, cluster] | iid CI | tile CI | block CI |
|---|---:|---|---|---|---|---|---|---|---|---|
| A | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN] | 0.0029 [-0.0021, 0.0080] | [-0.0023, 0.0077] | [-0.0012, 0.0055] | [-0.0024, 0.0085] |
| A | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN_free] | 0.0027 [-0.0025, 0.0077] | [-0.0026, 0.0074] | [-0.0005, 0.0050] | [-0.0023, 0.0084] |
| A | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=none] | 0.0023 [-0.0028, 0.0073] | [-0.0029, 0.0071] | [-0.0020, 0.0050] | [-0.0031, 0.0079] |
| A | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN] | 0.0017 [-0.0026, 0.0063] | [-0.0028, 0.0061] | [-0.0031, 0.0044] | [-0.0034, 0.0072] |
| A | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | 0.0016 [-0.0030, 0.0061] | [-0.0031, 0.0059] | [-0.0025, 0.0041] | [-0.0034, 0.0070] |
| A | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0017 [-0.0026, 0.0063] | [-0.0029, 0.0062] | [-0.0031, 0.0044] | [-0.0034, 0.0072] |
| A | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN] | 0.0039 [-0.0020, 0.0095] | [-0.0016, 0.0093] | [-0.0030, 0.0106] | [-0.0011, 0.0085] |
| A | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN_free] | 0.0040 [-0.0011, 0.0095] | [-0.0013, 0.0092] | [-0.0025, 0.0097] | [-0.0009, 0.0081] |
| A | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=none] | 0.0035 [-0.0022, 0.0091] | [-0.0020, 0.0089] | [-0.0032, 0.0102] | [-0.0014, 0.0081] |
| A | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN] | 0.0029 [-0.0014, 0.0073] | [-0.0016, 0.0074] | [-0.0035, 0.0107] | [-0.0014, 0.0066] |
| A | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN_free] | 0.0028 [-0.0015, 0.0073] | [-0.0017, 0.0074] | [-0.0036, 0.0108] | [-0.0016, 0.0066] |
| A | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0029 [-0.0014, 0.0074] | [-0.0016, 0.0074] | [-0.0034, 0.0108] | [-0.0013, 0.0066] |
| A | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0295 [0.0217, 0.0383] | [0.0225, 0.0380] | [0.0194, 0.0351] | [0.0206, 0.0386] |
| A | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN | 0.0238 [0.0165, 0.0305] | [0.0174, 0.0301] | [0.0132, 0.0281] | [0.0163, 0.0311] |
| A | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN_free | 0.0238 [0.0165, 0.0306] | [0.0174, 0.0301] | [0.0132, 0.0282] | [0.0163, 0.0312] |
| A | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0237 [0.0164, 0.0304] | [0.0171, 0.0299] | [0.0132, 0.0276] | [0.0162, 0.0310] |
| A | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN] | 0.0095 [-0.0052, 0.0240] | [-0.0046, 0.0247] | [0.0031, 0.0219] | [-0.0058, 0.0238] |
| A | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN_free] | 0.0083 [-0.0051, 0.0212] | [-0.0047, 0.0221] | [0.0010, 0.0192] | [-0.0040, 0.0208] |
| A | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=none] | 0.0093 [-0.0056, 0.0237] | [-0.0049, 0.0246] | [0.0031, 0.0215] | [-0.0063, 0.0240] |
| A | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN] | 0.0108 [-0.0062, 0.0269] | [-0.0045, 0.0278] | [0.0040, 0.0189] | [-0.0043, 0.0261] |
| A | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | 0.0104 [-0.0062, 0.0256] | [-0.0046, 0.0268] | [0.0012, 0.0201] | [-0.0042, 0.0253] |
| A | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0108 [-0.0061, 0.0270] | [-0.0044, 0.0279] | [0.0040, 0.0190] | [-0.0043, 0.0261] |
| A | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN] | 0.0120 [-0.0012, 0.0251] | [-0.0015, 0.0255] | [0.0041, 0.0254] | [-0.0009, 0.0286] |
| A | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN_free] | 0.0067 [-0.0056, 0.0181] | [-0.0055, 0.0187] | [-0.0029, 0.0184] | [-0.0052, 0.0210] |
| A | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=none] | 0.0121 [-0.0019, 0.0243] | [-0.0015, 0.0248] | [0.0036, 0.0235] | [-0.0013, 0.0286] |
| A | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN] | 0.0095 [-0.0091, 0.0259] | [-0.0083, 0.0288] | [0.0050, 0.0224] | [-0.0071, 0.0273] |
| A | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN_free] | 0.0084 [-0.0078, 0.0235] | [-0.0078, 0.0250] | [0.0011, 0.0239] | [-0.0078, 0.0251] |
| A | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0098 [-0.0088, 0.0260] | [-0.0081, 0.0291] | [0.0052, 0.0222] | [-0.0068, 0.0276] |
| A | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0046 [-0.0070, 0.0158] | [-0.0072, 0.0154] | [-0.0013, 0.0092] | [-0.0043, 0.0143] |
| A | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN | 0.0128 [0.0023, 0.0239] | [0.0017, 0.0229] | [0.0079, 0.0158] | [0.0031, 0.0228] |
| A | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN_free | 0.0128 [0.0023, 0.0240] | [0.0018, 0.0230] | [0.0079, 0.0158] | [0.0032, 0.0229] |
| A | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0119 [0.0015, 0.0219] | [0.0017, 0.0212] | [0.0068, 0.0183] | [0.0021, 0.0217] |
| A | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN] | 0.0061 [-0.0010, 0.0135] | [-0.0014, 0.0137] | [0.0018, 0.0112] | [-0.0002, 0.0134] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN] | 0.0059 [-0.0001, 0.0118] | [-0.0005, 0.0122] | [0.0036, 0.0087] | [0.0004, 0.0119] |
| A | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN_free] | 0.0060 [0.0011, 0.0112] | [0.0010, 0.0115] | [0.0044, 0.0092] | [0.0019, 0.0104] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN_free] | 0.0060 [0.0011, 0.0112] | [0.0010, 0.0115] | [0.0044, 0.0092] | [0.0019, 0.0104] |
| A | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=none] | 0.0060 [-0.0011, 0.0135] | [-0.0014, 0.0137] | [0.0020, 0.0110] | [-0.0005, 0.0134] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=none] | 0.0059 [-0.0001, 0.0119] | [-0.0006, 0.0123] | [0.0036, 0.0087] | [0.0004, 0.0120] |
| A | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN] | 0.0069 [-0.0016, 0.0153] | [-0.0010, 0.0155] | [0.0043, 0.0111] | [-0.0007, 0.0149] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN] | 0.0066 [0.0005, 0.0132] | [0.0004, 0.0131] | [0.0037, 0.0122] | [0.0010, 0.0127] |
| A | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | 0.0074 [-0.0003, 0.0155] | [-0.0002, 0.0156] | [0.0043, 0.0116] | [0.0005, 0.0153] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | 0.0071 [0.0015, 0.0131] | [0.0014, 0.0129] | [0.0040, 0.0127] | [0.0023, 0.0126] |
| A | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0069 [-0.0016, 0.0153] | [-0.0010, 0.0156] | [0.0044, 0.0111] | [-0.0007, 0.0150] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0066 [0.0005, 0.0132] | [0.0004, 0.0131] | [0.0037, 0.0122] | [0.0010, 0.0128] |
| A | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN] | 0.0046 [-0.0023, 0.0115] | [-0.0028, 0.0123] | [-0.0004, 0.0099] | [-0.0028, 0.0126] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN] | 0.0044 [-0.0025, 0.0114] | [-0.0030, 0.0120] | [-0.0006, 0.0099] | [-0.0029, 0.0122] |
| A | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN_free] | 0.0020 [-0.0044, 0.0082] | [-0.0048, 0.0085] | [-0.0033, 0.0085] | [-0.0046, 0.0088] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN_free] | 0.0019 [-0.0022, 0.0058] | [-0.0021, 0.0061] | [-0.0001, 0.0049] | [-0.0018, 0.0058] |
| A | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=none] | 0.0045 [-0.0027, 0.0115] | [-0.0033, 0.0121] | [-0.0010, 0.0103] | [-0.0032, 0.0125] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=none] | 0.0043 [-0.0004, 0.0089] | [-0.0007, 0.0092] | [0.0005, 0.0096] | [-0.0006, 0.0094] |
| A | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN] | 0.0046 [-0.0017, 0.0105] | [-0.0020, 0.0112] | [0.0026, 0.0088] | [-0.0022, 0.0114] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN] | 0.0040 [-0.0022, 0.0101] | [-0.0026, 0.0106] | [0.0012, 0.0088] | [-0.0025, 0.0104] |
| A | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN_free] | 0.0033 [-0.0018, 0.0084] | [-0.0023, 0.0086] | [0.0000, 0.0095] | [-0.0025, 0.0089] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN_free] | 0.0027 [-0.0026, 0.0076] | [-0.0027, 0.0080] | [-0.0014, 0.0095] | [-0.0029, 0.0083] |
| A | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0046 [-0.0017, 0.0106] | [-0.0020, 0.0113] | [0.0026, 0.0088] | [-0.0022, 0.0114] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0040 [-0.0022, 0.0101] | [-0.0026, 0.0106] | [0.0012, 0.0088] | [-0.0026, 0.0105] |
| A | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0024 [-0.0048, 0.0097] | [-0.0040, 0.0101] | [-0.0010, 0.0050] | [-0.0047, 0.0100] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0032 [-0.0046, 0.0120] | [-0.0039, 0.0120] | [0.0013, 0.0050] | [-0.0045, 0.0125] |
| A | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN | 0.0047 [-0.0000, 0.0099] | [0.0001, 0.0096] | [0.0023, 0.0071] | [-0.0003, 0.0093] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN | 0.0047 [-0.0000, 0.0099] | [0.0001, 0.0096] | [0.0023, 0.0071] | [-0.0003, 0.0093] |
| A | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN_free | 0.0047 [-0.0000, 0.0099] | [0.0001, 0.0096] | [0.0023, 0.0071] | [-0.0003, 0.0093] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN_free | 0.0047 [-0.0000, 0.0099] | [0.0001, 0.0096] | [0.0023, 0.0071] | [-0.0003, 0.0093] |
| A | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0034 [-0.0010, 0.0079] | [-0.0007, 0.0079] | [0.0011, 0.0067] | [-0.0014, 0.0080] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0034 [-0.0010, 0.0079] | [-0.0007, 0.0079] | [0.0011, 0.0067] | [-0.0014, 0.0080] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=map, area=logN] | 0.0034 [-0.0016, 0.0082] | [-0.0016, 0.0084] | [0.0008, 0.0047] | [-0.0023, 0.0085] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=map, area=none] | 0.0033 [-0.0018, 0.0081] | [-0.0017, 0.0081] | [0.0004, 0.0047] | [-0.0026, 0.0084] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=map, area=logN] | 0.0022 [-0.0022, 0.0064] | [-0.0023, 0.0063] | [-0.0014, 0.0045] | [-0.0032, 0.0067] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=map, area=none] | 0.0023 [-0.0022, 0.0065] | [-0.0022, 0.0063] | [-0.0014, 0.0045] | [-0.0032, 0.0068] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN] | 0.0034 [-0.0017, 0.0082] | [-0.0017, 0.0085] | [0.0011, 0.0046] | [-0.0028, 0.0085] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN_free] | 0.0033 [-0.0016, 0.0082] | [-0.0018, 0.0083] | [0.0003, 0.0053] | [-0.0021, 0.0085] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=none] | 0.0028 [-0.0020, 0.0076] | [-0.0022, 0.0078] | [-0.0006, 0.0051] | [-0.0026, 0.0081] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN] | 0.0019 [-0.0026, 0.0062] | [-0.0026, 0.0064] | [-0.0016, 0.0046] | [-0.0036, 0.0067] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | 0.0017 [-0.0030, 0.0059] | [-0.0029, 0.0062] | [-0.0011, 0.0043] | [-0.0035, 0.0064] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0019 [-0.0026, 0.0062] | [-0.0026, 0.0064] | [-0.0016, 0.0046] | [-0.0036, 0.0067] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=pooled, area=logN] | 0.0027 [-0.0022, 0.0076] | [-0.0024, 0.0077] | [0.0004, 0.0039] | [-0.0031, 0.0080] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=pooled, area=none] | 0.0020 [-0.0029, 0.0068] | [-0.0030, 0.0069] | [-0.0017, 0.0049] | [-0.0035, 0.0074] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=pooled, area=logN] | 0.0014 [-0.0032, 0.0056] | [-0.0031, 0.0058] | [-0.0031, 0.0039] | [-0.0038, 0.0058] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=pooled, area=none] | 0.0015 [-0.0031, 0.0056] | [-0.0031, 0.0058] | [-0.0031, 0.0039] | [-0.0038, 0.0059] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN] | 0.0036 [-0.0018, 0.0090] | [-0.0013, 0.0089] | [-0.0028, 0.0104] | [-0.0009, 0.0081] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN_free] | 0.0037 [-0.0016, 0.0092] | [-0.0012, 0.0090] | [-0.0026, 0.0105] | [-0.0006, 0.0083] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=none] | 0.0035 [-0.0018, 0.0090] | [-0.0014, 0.0088] | [-0.0029, 0.0103] | [-0.0009, 0.0080] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN] | 0.0019 [-0.0027, 0.0064] | [-0.0022, 0.0063] | [-0.0056, 0.0103] | [-0.0022, 0.0059] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN_free] | 0.0019 [-0.0027, 0.0064] | [-0.0022, 0.0063] | [-0.0056, 0.0106] | [-0.0021, 0.0060] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0020 [-0.0026, 0.0065] | [-0.0021, 0.0063] | [-0.0056, 0.0104] | [-0.0021, 0.0060] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray_clip, ln=none, area=logN] | 0.0025 [-0.0018, 0.0068] | [-0.0016, 0.0067] | [-0.0003, 0.0049] | [-0.0033, 0.0075] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray_clip, ln=none, area=none] | 0.0026 [-0.0018, 0.0068] | [-0.0016, 0.0067] | [-0.0003, 0.0049] | [-0.0033, 0.0076] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray_clip, ln=none, area=logN] | 0.0040 [-0.0010, 0.0089] | [-0.0008, 0.0086] | [0.0022, 0.0074] | [-0.0011, 0.0086] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray_clip, ln=none, area=none] | 0.0040 [-0.0009, 0.0089] | [-0.0008, 0.0087] | [0.0022, 0.0074] | [-0.0011, 0.0086] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray_imagenet, ln=none, area=logN] | 0.0033 [-0.0012, 0.0076] | [-0.0009, 0.0077] | [0.0008, 0.0065] | [-0.0016, 0.0082] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray_imagenet, ln=none, area=none] | 0.0033 [-0.0012, 0.0076] | [-0.0010, 0.0076] | [0.0007, 0.0065] | [-0.0017, 0.0082] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray_imagenet, ln=none, area=logN] | -0.0161 [-0.0512, 0.0003] | [-0.0451, 0.0008] | [-0.0345, -0.0002] | [-0.0418, 0.0002] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray_imagenet, ln=none, area=none] | -0.0159 [-0.0510, 0.0004] | [-0.0450, 0.0009] | [-0.0344, -0.0001] | [-0.0416, 0.0003] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2, ln=none, area=logN] | -0.0001 [-0.0060, 0.0059] | [-0.0060, 0.0056] | [-0.0050, 0.0027] | [-0.0064, 0.0062] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2, ln=none, area=none] | 0.0001 [-0.0059, 0.0060] | [-0.0059, 0.0057] | [-0.0049, 0.0028] | [-0.0062, 0.0063] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2, ln=none, area=logN] | 0.0039 [-0.0036, 0.0109] | [-0.0030, 0.0107] | [-0.0005, 0.0108] | [-0.0025, 0.0109] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2, ln=none, area=none] | 0.0041 [-0.0034, 0.0111] | [-0.0029, 0.0109] | [-0.0004, 0.0110] | [-0.0023, 0.0111] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2_clip, ln=none, area=logN] | 0.0036 [-0.0019, 0.0093] | [-0.0019, 0.0094] | [-0.0020, 0.0053] | [-0.0025, 0.0094] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2_clip, ln=none, area=none] | 0.0036 [-0.0020, 0.0092] | [-0.0020, 0.0094] | [-0.0021, 0.0053] | [-0.0026, 0.0093] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2_clip, ln=none, area=logN] | -0.0001 [-0.0073, 0.0060] | [-0.0081, 0.0063] | [-0.0041, 0.0035] | [-0.0060, 0.0055] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2_clip, ln=none, area=none] | -0.0001 [-0.0072, 0.0061] | [-0.0081, 0.0063] | [-0.0040, 0.0036] | [-0.0060, 0.0055] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2_imagenet, ln=none, area=logN] | 0.0071 [0.0007, 0.0134] | [0.0007, 0.0129] | [0.0011, 0.0104] | [0.0012, 0.0133] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2_imagenet, ln=none, area=none] | 0.0070 [0.0007, 0.0133] | [0.0008, 0.0128] | [0.0011, 0.0103] | [0.0011, 0.0132] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2_imagenet, ln=none, area=logN] | 0.0109 [0.0053, 0.0167] | [0.0050, 0.0170] | [0.0045, 0.0151] | [0.0049, 0.0169] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2_imagenet, ln=none, area=none] | 0.0109 [0.0053, 0.0166] | [0.0050, 0.0170] | [0.0046, 0.0150] | [0.0049, 0.0169] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0302 [0.0224, 0.0384] | [0.0224, 0.0388] | [0.0199, 0.0358] | [0.0213, 0.0390] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN | 0.0229 [0.0161, 0.0293] | [0.0158, 0.0292] | [0.0125, 0.0287] | [0.0151, 0.0310] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN_free | 0.0229 [0.0161, 0.0293] | [0.0158, 0.0292] | [0.0126, 0.0287] | [0.0151, 0.0310] |
| B | 0 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0227 [0.0160, 0.0290] | [0.0157, 0.0289] | [0.0124, 0.0279] | [0.0149, 0.0306] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=map, area=logN] | 0.0105 [-0.0039, 0.0246] | [-0.0034, 0.0248] | [0.0042, 0.0228] | [-0.0027, 0.0235] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=map, area=none] | 0.0106 [-0.0039, 0.0250] | [-0.0033, 0.0249] | [0.0043, 0.0230] | [-0.0027, 0.0237] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=map, area=logN] | 0.0097 [-0.0060, 0.0263] | [-0.0059, 0.0258] | [0.0031, 0.0215] | [-0.0043, 0.0221] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=map, area=none] | 0.0098 [-0.0061, 0.0264] | [-0.0059, 0.0258] | [0.0032, 0.0215] | [-0.0044, 0.0221] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN] | 0.0084 [-0.0063, 0.0228] | [-0.0068, 0.0237] | [-0.0011, 0.0246] | [-0.0054, 0.0225] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN_free] | 0.0074 [-0.0055, 0.0203] | [-0.0053, 0.0213] | [-0.0013, 0.0227] | [-0.0045, 0.0201] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=none] | 0.0083 [-0.0066, 0.0227] | [-0.0071, 0.0238] | [-0.0007, 0.0242] | [-0.0057, 0.0226] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN] | 0.0093 [-0.0064, 0.0260] | [-0.0070, 0.0254] | [0.0015, 0.0217] | [-0.0052, 0.0228] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | 0.0094 [-0.0053, 0.0262] | [-0.0064, 0.0242] | [-0.0009, 0.0215] | [-0.0045, 0.0230] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0094 [-0.0064, 0.0261] | [-0.0070, 0.0256] | [0.0015, 0.0218] | [-0.0052, 0.0228] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=pooled, area=logN] | 0.0091 [-0.0060, 0.0232] | [-0.0056, 0.0241] | [0.0012, 0.0243] | [-0.0039, 0.0225] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=pooled, area=none] | 0.0090 [-0.0063, 0.0234] | [-0.0060, 0.0240] | [0.0012, 0.0239] | [-0.0044, 0.0226] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=pooled, area=logN] | 0.0114 [-0.0051, 0.0288] | [-0.0047, 0.0283] | [0.0040, 0.0228] | [-0.0036, 0.0242] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=pooled, area=none] | 0.0114 [-0.0051, 0.0289] | [-0.0047, 0.0283] | [0.0041, 0.0227] | [-0.0035, 0.0243] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN] | 0.0109 [-0.0014, 0.0228] | [-0.0020, 0.0237] | [0.0058, 0.0226] | [-0.0019, 0.0246] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN_free] | 0.0054 [-0.0065, 0.0159] | [-0.0073, 0.0177] | [-0.0036, 0.0192] | [-0.0057, 0.0175] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=none] | 0.0116 [-0.0009, 0.0237] | [-0.0015, 0.0244] | [0.0063, 0.0235] | [-0.0014, 0.0257] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN] | 0.0083 [-0.0081, 0.0229] | [-0.0078, 0.0234] | [0.0031, 0.0190] | [-0.0091, 0.0251] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN_free] | 0.0061 [-0.0093, 0.0215] | [-0.0092, 0.0202] | [-0.0014, 0.0222] | [-0.0103, 0.0237] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0085 [-0.0079, 0.0232] | [-0.0075, 0.0235] | [0.0032, 0.0190] | [-0.0088, 0.0251] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray_clip, ln=none, area=logN] | 0.0099 [-0.0056, 0.0263] | [-0.0063, 0.0261] | [-0.0009, 0.0206] | [-0.0059, 0.0254] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray_clip, ln=none, area=none] | 0.0099 [-0.0056, 0.0264] | [-0.0063, 0.0261] | [-0.0007, 0.0206] | [-0.0059, 0.0255] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray_clip, ln=none, area=logN] | 0.0021 [-0.0121, 0.0152] | [-0.0100, 0.0144] | [-0.0100, 0.0209] | [-0.0124, 0.0159] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray_clip, ln=none, area=none] | 0.0023 [-0.0117, 0.0155] | [-0.0098, 0.0147] | [-0.0099, 0.0211] | [-0.0122, 0.0161] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray_imagenet, ln=none, area=logN] | 0.0049 [-0.0073, 0.0171] | [-0.0077, 0.0170] | [-0.0081, 0.0230] | [-0.0077, 0.0175] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray_imagenet, ln=none, area=none] | 0.0049 [-0.0073, 0.0171] | [-0.0077, 0.0171] | [-0.0080, 0.0230] | [-0.0076, 0.0175] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray_imagenet, ln=none, area=logN] | -0.0916 [-0.1791, -0.0364] | [-0.1723, -0.0386] | [-0.1543, -0.0441] | [-0.1746, -0.0391] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray_imagenet, ln=none, area=none] | -0.0913 [-0.1783, -0.0363] | [-0.1720, -0.0383] | [-0.1546, -0.0433] | [-0.1743, -0.0387] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2, ln=none, area=logN] | 0.0041 [-0.0104, 0.0177] | [-0.0095, 0.0173] | [-0.0027, 0.0096] | [-0.0102, 0.0193] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2, ln=none, area=none] | 0.0041 [-0.0105, 0.0177] | [-0.0095, 0.0174] | [-0.0027, 0.0096] | [-0.0102, 0.0193] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2, ln=none, area=logN] | -0.0082 [-0.0228, 0.0074] | [-0.0239, 0.0061] | [-0.0158, 0.0066] | [-0.0201, 0.0054] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2, ln=none, area=none] | -0.0078 [-0.0225, 0.0075] | [-0.0235, 0.0065] | [-0.0157, 0.0074] | [-0.0198, 0.0062] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2_clip, ln=none, area=logN] | 0.0073 [-0.0117, 0.0243] | [-0.0111, 0.0246] | [-0.0044, 0.0167] | [-0.0125, 0.0297] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2_clip, ln=none, area=none] | 0.0074 [-0.0117, 0.0245] | [-0.0111, 0.0247] | [-0.0043, 0.0168] | [-0.0124, 0.0300] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2_clip, ln=none, area=logN] | -0.0016 [-0.0161, 0.0134] | [-0.0175, 0.0133] | [-0.0074, 0.0051] | [-0.0138, 0.0127] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2_clip, ln=none, area=none] | -0.0011 [-0.0157, 0.0136] | [-0.0170, 0.0143] | [-0.0066, 0.0060] | [-0.0132, 0.0134] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2_imagenet, ln=none, area=logN] | 0.0081 [-0.0063, 0.0210] | [-0.0042, 0.0211] | [-0.0028, 0.0217] | [-0.0044, 0.0199] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2_imagenet, ln=none, area=none] | 0.0081 [-0.0064, 0.0211] | [-0.0042, 0.0211] | [-0.0028, 0.0218] | [-0.0044, 0.0199] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2_imagenet, ln=none, area=logN] | 0.0107 [-0.0124, 0.0318] | [-0.0122, 0.0310] | [-0.0080, 0.0405] | [-0.0129, 0.0346] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2_imagenet, ln=none, area=none] | 0.0114 [-0.0116, 0.0325] | [-0.0120, 0.0319] | [-0.0078, 0.0420] | [-0.0126, 0.0356] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0043 [-0.0066, 0.0156] | [-0.0063, 0.0148] | [-0.0024, 0.0094] | [-0.0050, 0.0140] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN | 0.0139 [0.0033, 0.0246] | [0.0036, 0.0244] | [0.0079, 0.0181] | [0.0027, 0.0240] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN_free | 0.0139 [0.0033, 0.0246] | [0.0036, 0.0244] | [0.0079, 0.0182] | [0.0027, 0.0241] |
| B | 0 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0126 [0.0023, 0.0230] | [0.0022, 0.0218] | [0.0065, 0.0164] | [0.0014, 0.0223] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=map, area=logN] | 0.0076 [0.0004, 0.0151] | [0.0005, 0.0150] | [0.0027, 0.0145] | [0.0011, 0.0144] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=map, area=logN] | 0.0074 [0.0001, 0.0148] | [0.0002, 0.0149] | [0.0025, 0.0145] | [0.0009, 0.0143] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=map, area=none] | 0.0076 [0.0004, 0.0152] | [0.0004, 0.0151] | [0.0028, 0.0145] | [0.0011, 0.0145] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=map, area=none] | 0.0074 [0.0001, 0.0150] | [0.0001, 0.0150] | [0.0026, 0.0145] | [0.0007, 0.0144] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=map, area=logN] | 0.0074 [0.0010, 0.0135] | [0.0007, 0.0141] | [0.0037, 0.0137] | [0.0018, 0.0130] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=map, area=logN] | 0.0074 [0.0010, 0.0135] | [0.0007, 0.0141] | [0.0037, 0.0137] | [0.0017, 0.0130] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=map, area=none] | 0.0075 [0.0010, 0.0135] | [0.0007, 0.0141] | [0.0037, 0.0137] | [0.0018, 0.0130] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=map, area=none] | 0.0074 [0.0010, 0.0135] | [0.0007, 0.0141] | [0.0037, 0.0137] | [0.0017, 0.0130] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN] | 0.0060 [-0.0016, 0.0130] | [-0.0015, 0.0136] | [0.0010, 0.0127] | [-0.0002, 0.0126] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN] | 0.0058 [-0.0008, 0.0121] | [-0.0005, 0.0120] | [0.0031, 0.0096] | [0.0003, 0.0112] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN_free] | 0.0059 [0.0007, 0.0112] | [0.0003, 0.0111] | [0.0038, 0.0102] | [0.0018, 0.0100] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN_free] | 0.0059 [0.0007, 0.0111] | [0.0003, 0.0111] | [0.0038, 0.0102] | [0.0018, 0.0100] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=none] | 0.0060 [-0.0016, 0.0132] | [-0.0016, 0.0136] | [0.0012, 0.0126] | [-0.0003, 0.0128] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=none] | 0.0058 [-0.0009, 0.0121] | [-0.0005, 0.0120] | [0.0031, 0.0096] | [0.0003, 0.0113] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN] | 0.0061 [-0.0021, 0.0139] | [-0.0024, 0.0152] | [0.0029, 0.0127] | [-0.0018, 0.0137] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN] | 0.0058 [-0.0003, 0.0120] | [-0.0011, 0.0124] | [0.0024, 0.0131] | [0.0003, 0.0119] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | 0.0069 [-0.0007, 0.0148] | [-0.0012, 0.0150] | [0.0024, 0.0139] | [-0.0007, 0.0143] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | 0.0065 [0.0011, 0.0121] | [0.0005, 0.0125] | [0.0022, 0.0139] | [0.0011, 0.0120] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0061 [-0.0020, 0.0140] | [-0.0024, 0.0152] | [0.0030, 0.0127] | [-0.0019, 0.0138] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0058 [-0.0003, 0.0120] | [-0.0011, 0.0124] | [0.0024, 0.0131] | [0.0003, 0.0119] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=pooled, area=logN] | 0.0063 [-0.0013, 0.0134] | [-0.0011, 0.0135] | [0.0021, 0.0124] | [-0.0001, 0.0129] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=pooled, area=logN] | 0.0061 [-0.0015, 0.0133] | [-0.0012, 0.0134] | [0.0020, 0.0124] | [-0.0004, 0.0129] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=pooled, area=none] | 0.0062 [-0.0014, 0.0135] | [-0.0012, 0.0134] | [0.0023, 0.0122] | [-0.0002, 0.0131] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field [allsub, gray, ln=pooled, area=none] | 0.0061 [-0.0001, 0.0123] | [-0.0003, 0.0120] | [0.0041, 0.0093] | [0.0008, 0.0114] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=pooled, area=logN] | 0.0076 [0.0010, 0.0139] | [0.0007, 0.0143] | [0.0040, 0.0138] | [0.0018, 0.0131] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=pooled, area=logN] | 0.0076 [0.0010, 0.0139] | [0.0007, 0.0143] | [0.0040, 0.0138] | [0.0018, 0.0131] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=pooled, area=none] | 0.0076 [0.0010, 0.0139] | [0.0007, 0.0143] | [0.0040, 0.0138] | [0.0018, 0.0132] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=pooled, area=none] | 0.0076 [0.0010, 0.0139] | [0.0007, 0.0143] | [0.0040, 0.0138] | [0.0018, 0.0132] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN] | 0.0042 [-0.0030, 0.0110] | [-0.0031, 0.0107] | [-0.0003, 0.0089] | [-0.0031, 0.0125] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN] | 0.0040 [-0.0031, 0.0108] | [-0.0032, 0.0107] | [-0.0004, 0.0084] | [-0.0032, 0.0121] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN_free] | 0.0012 [-0.0031, 0.0054] | [-0.0026, 0.0056] | [-0.0004, 0.0036] | [-0.0023, 0.0054] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN_free] | 0.0012 [-0.0031, 0.0054] | [-0.0026, 0.0056] | [-0.0004, 0.0036] | [-0.0023, 0.0054] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=none] | 0.0042 [-0.0030, 0.0108] | [-0.0033, 0.0110] | [-0.0007, 0.0087] | [-0.0032, 0.0125] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=none] | 0.0041 [-0.0006, 0.0086] | [-0.0003, 0.0090] | [0.0015, 0.0084] | [-0.0003, 0.0091] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN] | 0.0030 [-0.0031, 0.0091] | [-0.0032, 0.0092] | [0.0010, 0.0072] | [-0.0034, 0.0097] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN] | 0.0015 [-0.0060, 0.0083] | [-0.0062, 0.0083] | [-0.0017, 0.0072] | [-0.0051, 0.0085] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN_free] | 0.0011 [-0.0042, 0.0061] | [-0.0041, 0.0062] | [-0.0023, 0.0058] | [-0.0047, 0.0073] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN_free] | -0.0014 [-0.0054, 0.0024] | [-0.0050, 0.0025] | [-0.0022, -0.0000] | [-0.0047, 0.0025] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0031 [-0.0030, 0.0091] | [-0.0031, 0.0093] | [0.0009, 0.0073] | [-0.0033, 0.0097] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0017 [-0.0055, 0.0084] | [-0.0058, 0.0085] | [-0.0012, 0.0072] | [-0.0049, 0.0086] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray_clip, ln=none, area=logN] | 0.0061 [-0.0002, 0.0123] | [-0.0005, 0.0128] | [0.0012, 0.0134] | [0.0001, 0.0123] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray_clip, ln=none, area=logN] | 0.0060 [-0.0002, 0.0121] | [-0.0005, 0.0127] | [0.0009, 0.0134] | [-0.0001, 0.0122] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray_clip, ln=none, area=none] | 0.0061 [-0.0001, 0.0123] | [-0.0004, 0.0128] | [0.0012, 0.0134] | [0.0001, 0.0124] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray_clip, ln=none, area=none] | 0.0060 [-0.0002, 0.0121] | [-0.0004, 0.0127] | [0.0009, 0.0134] | [-0.0001, 0.0122] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray_clip, ln=none, area=logN] | 0.0027 [-0.0041, 0.0094] | [-0.0041, 0.0093] | [-0.0008, 0.0083] | [-0.0055, 0.0111] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray_clip, ln=none, area=logN] | 0.0012 [-0.0071, 0.0089] | [-0.0078, 0.0088] | [-0.0046, 0.0083] | [-0.0075, 0.0107] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray_clip, ln=none, area=none] | 0.0028 [-0.0040, 0.0095] | [-0.0041, 0.0094] | [-0.0009, 0.0085] | [-0.0055, 0.0112] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray_clip, ln=none, area=none] | 0.0012 [-0.0070, 0.0090] | [-0.0078, 0.0089] | [-0.0046, 0.0085] | [-0.0074, 0.0107] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray_imagenet, ln=none, area=logN] | 0.0029 [-0.0036, 0.0088] | [-0.0033, 0.0096] | [-0.0029, 0.0110] | [-0.0029, 0.0091] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray_imagenet, ln=none, area=logN] | 0.0027 [-0.0039, 0.0087] | [-0.0034, 0.0093] | [-0.0032, 0.0110] | [-0.0033, 0.0090] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray_imagenet, ln=none, area=none] | 0.0029 [-0.0036, 0.0088] | [-0.0033, 0.0096] | [-0.0029, 0.0110] | [-0.0029, 0.0091] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray_imagenet, ln=none, area=none] | 0.0027 [-0.0038, 0.0087] | [-0.0034, 0.0093] | [-0.0032, 0.0110] | [-0.0033, 0.0090] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray_imagenet, ln=none, area=logN] | 0.0003 [-0.0079, 0.0087] | [-0.0081, 0.0079] | [-0.0043, 0.0094] | [-0.0077, 0.0086] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray_imagenet, ln=none, area=logN] | -0.4705 [-0.9918, -0.0094] | [-0.9886, -0.0095] | [-0.9005, -0.0346] | [-1.0662, -0.0103] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray_imagenet, ln=none, area=none] | 0.0004 [-0.0077, 0.0089] | [-0.0080, 0.0082] | [-0.0042, 0.0097] | [-0.0076, 0.0089] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray_imagenet, ln=none, area=none] | -0.4715 [-0.9937, -0.0093] | [-0.9905, -0.0095] | [-0.9025, -0.0345] | [-1.0685, -0.0101] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2, ln=none, area=logN] | 0.0010 [-0.0050, 0.0072] | [-0.0052, 0.0071] | [-0.0013, 0.0038] | [-0.0055, 0.0074] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2, ln=none, area=logN] | 0.0010 [-0.0052, 0.0071] | [-0.0052, 0.0071] | [-0.0013, 0.0038] | [-0.0055, 0.0074] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2, ln=none, area=none] | 0.0010 [-0.0050, 0.0072] | [-0.0052, 0.0071] | [-0.0012, 0.0038] | [-0.0055, 0.0074] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2, ln=none, area=none] | 0.0010 [-0.0052, 0.0071] | [-0.0052, 0.0071] | [-0.0012, 0.0038] | [-0.0055, 0.0074] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2, ln=none, area=logN] | -0.0018 [-0.0078, 0.0041] | [-0.0078, 0.0041] | [-0.0056, 0.0034] | [-0.0069, 0.0041] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2, ln=none, area=logN] | -0.0018 [-0.0078, 0.0041] | [-0.0078, 0.0041] | [-0.0056, 0.0034] | [-0.0069, 0.0041] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2, ln=none, area=none] | -0.0017 [-0.0077, 0.0044] | [-0.0078, 0.0043] | [-0.0055, 0.0036] | [-0.0069, 0.0042] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2, ln=none, area=none] | -0.0017 [-0.0077, 0.0044] | [-0.0078, 0.0043] | [-0.0055, 0.0036] | [-0.0069, 0.0042] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2_clip, ln=none, area=logN] | 0.0011 [-0.0052, 0.0078] | [-0.0053, 0.0076] | [-0.0021, 0.0038] | [-0.0071, 0.0099] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2_clip, ln=none, area=logN] | 0.0011 [-0.0053, 0.0078] | [-0.0053, 0.0076] | [-0.0022, 0.0038] | [-0.0072, 0.0099] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2_clip, ln=none, area=none] | 0.0011 [-0.0053, 0.0078] | [-0.0054, 0.0076] | [-0.0021, 0.0038] | [-0.0072, 0.0099] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2_clip, ln=none, area=none] | 0.0011 [-0.0053, 0.0078] | [-0.0054, 0.0076] | [-0.0022, 0.0038] | [-0.0073, 0.0099] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2_clip, ln=none, area=logN] | -0.0006 [-0.0068, 0.0061] | [-0.0076, 0.0058] | [-0.0033, 0.0033] | [-0.0060, 0.0056] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2_clip, ln=none, area=logN] | -0.0006 [-0.0068, 0.0061] | [-0.0076, 0.0058] | [-0.0033, 0.0033] | [-0.0060, 0.0056] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2_clip, ln=none, area=none] | -0.0005 [-0.0067, 0.0062] | [-0.0075, 0.0061] | [-0.0032, 0.0035] | [-0.0059, 0.0058] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2_clip, ln=none, area=none] | -0.0005 [-0.0067, 0.0062] | [-0.0075, 0.0061] | [-0.0032, 0.0035] | [-0.0059, 0.0058] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2_imagenet, ln=none, area=logN] | 0.0033 [-0.0032, 0.0097] | [-0.0033, 0.0095] | [-0.0015, 0.0133] | [-0.0027, 0.0099] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2_imagenet, ln=none, area=logN] | 0.0033 [-0.0032, 0.0097] | [-0.0033, 0.0095] | [-0.0015, 0.0133] | [-0.0027, 0.0099] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2_imagenet, ln=none, area=none] | 0.0033 [-0.0032, 0.0097] | [-0.0032, 0.0095] | [-0.0015, 0.0133] | [-0.0027, 0.0099] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, rgb2_imagenet, ln=none, area=none] | 0.0033 [-0.0032, 0.0097] | [-0.0032, 0.0095] | [-0.0015, 0.0133] | [-0.0027, 0.0099] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2_imagenet, ln=none, area=logN] | 0.0007 [-0.0072, 0.0084] | [-0.0076, 0.0082] | [-0.0033, 0.0099] | [-0.0072, 0.0090] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2_imagenet, ln=none, area=logN] | 0.0007 [-0.0072, 0.0084] | [-0.0076, 0.0082] | [-0.0033, 0.0099] | [-0.0072, 0.0090] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2_imagenet, ln=none, area=none] | 0.0009 [-0.0072, 0.0087] | [-0.0075, 0.0084] | [-0.0031, 0.0103] | [-0.0071, 0.0092] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, rgb2_imagenet, ln=none, area=none] | 0.0009 [-0.0072, 0.0087] | [-0.0075, 0.0084] | [-0.0031, 0.0103] | [-0.0072, 0.0092] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0025 [-0.0044, 0.0094] | [-0.0042, 0.0100] | [-0.0012, 0.0054] | [-0.0050, 0.0100] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0033 [-0.0041, 0.0114] | [-0.0041, 0.0119] | [0.0008, 0.0054] | [-0.0050, 0.0119] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN | 0.0050 [0.0001, 0.0101] | [0.0003, 0.0098] | [0.0019, 0.0076] | [-0.0002, 0.0098] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN | 0.0048 [-0.0001, 0.0100] | [0.0000, 0.0097] | [0.0014, 0.0076] | [-0.0005, 0.0097] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN_free | 0.0050 [0.0001, 0.0102] | [0.0002, 0.0100] | [0.0018, 0.0074] | [-0.0003, 0.0100] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN_free | 0.0048 [-0.0002, 0.0101] | [-0.0000, 0.0099] | [0.0013, 0.0074] | [-0.0005, 0.0099] |
| B | 0 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0038 [-0.0007, 0.0083] | [-0.0004, 0.0081] | [0.0013, 0.0072] | [-0.0008, 0.0086] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0033 [-0.0011, 0.0079] | [-0.0011, 0.0077] | [0.0001, 0.0072] | [-0.0018, 0.0082] |
| B | 1 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0020 [-0.0026, 0.0062] | [-0.0026, 0.0065] | [-0.0015, 0.0046] | [-0.0036, 0.0068] |
| B | 1 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0020 [-0.0026, 0.0064] | [-0.0021, 0.0063] | [-0.0057, 0.0104] | [-0.0020, 0.0060] |
| B | 1 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0301 [0.0224, 0.0384] | [0.0224, 0.0387] | [0.0198, 0.0358] | [0.0213, 0.0390] |
| B | 1 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0227 [0.0159, 0.0292] | [0.0157, 0.0291] | [0.0124, 0.0281] | [0.0148, 0.0308] |
| B | 1 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0092 [-0.0064, 0.0258] | [-0.0075, 0.0257] | [0.0016, 0.0217] | [-0.0055, 0.0228] |
| B | 1 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0079 [-0.0086, 0.0226] | [-0.0081, 0.0231] | [0.0031, 0.0184] | [-0.0093, 0.0252] |
| B | 1 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0046 [-0.0066, 0.0159] | [-0.0062, 0.0151] | [-0.0022, 0.0097] | [-0.0049, 0.0142] |
| B | 1 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0130 [0.0028, 0.0235] | [0.0024, 0.0225] | [0.0071, 0.0171] | [0.0016, 0.0228] |
| B | 1 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0061 [-0.0021, 0.0140] | [-0.0024, 0.0151] | [0.0026, 0.0130] | [-0.0019, 0.0139] |
| B | 1 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0058 [-0.0003, 0.0121] | [-0.0010, 0.0124] | [0.0024, 0.0131] | [0.0003, 0.0120] |
| B | 1 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0029 [-0.0035, 0.0090] | [-0.0035, 0.0092] | [0.0008, 0.0071] | [-0.0038, 0.0097] |
| B | 1 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0017 [-0.0054, 0.0084] | [-0.0056, 0.0084] | [-0.0009, 0.0071] | [-0.0051, 0.0085] |
| B | 1 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0026 [-0.0043, 0.0095] | [-0.0042, 0.0101] | [-0.0012, 0.0054] | [-0.0050, 0.0101] |
| B | 1 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0033 [-0.0041, 0.0114] | [-0.0040, 0.0119] | [0.0008, 0.0054] | [-0.0050, 0.0119] |
| B | 1 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0039 [-0.0007, 0.0085] | [-0.0003, 0.0082] | [0.0013, 0.0073] | [-0.0008, 0.0087] |
| B | 1 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0033 [-0.0010, 0.0080] | [-0.0011, 0.0078] | [0.0001, 0.0073] | [-0.0018, 0.0083] |
| B | 5 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0019 [-0.0028, 0.0062] | [-0.0028, 0.0064] | [-0.0015, 0.0044] | [-0.0037, 0.0068] |
| B | 5 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0020 [-0.0026, 0.0063] | [-0.0022, 0.0062] | [-0.0060, 0.0102] | [-0.0021, 0.0061] |
| B | 5 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0301 [0.0224, 0.0384] | [0.0223, 0.0387] | [0.0198, 0.0358] | [0.0213, 0.0389] |
| B | 5 | presence | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0226 [0.0157, 0.0289] | [0.0157, 0.0287] | [0.0115, 0.0281] | [0.0145, 0.0303] |
| B | 5 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0091 [-0.0069, 0.0259] | [-0.0078, 0.0255] | [0.0003, 0.0233] | [-0.0055, 0.0232] |
| B | 5 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0074 [-0.0091, 0.0227] | [-0.0085, 0.0230] | [0.0023, 0.0185] | [-0.0095, 0.0251] |
| B | 5 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0049 [-0.0066, 0.0164] | [-0.0061, 0.0157] | [-0.0021, 0.0104] | [-0.0048, 0.0150] |
| B | 5 | binary_class | - | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0129 [0.0027, 0.0235] | [0.0024, 0.0225] | [0.0068, 0.0166] | [0.0016, 0.0228] |
| B | 5 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0060 [-0.0018, 0.0143] | [-0.0024, 0.0150] | [0.0024, 0.0135] | [-0.0019, 0.0136] |
| B | 5 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0057 [-0.0004, 0.0120] | [-0.0011, 0.0121] | [0.0020, 0.0135] | [0.0001, 0.0120] |
| B | 5 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0026 [-0.0038, 0.0088] | [-0.0038, 0.0089] | [0.0004, 0.0070] | [-0.0039, 0.0093] |
| B | 5 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0013 [-0.0059, 0.0080] | [-0.0062, 0.0081] | [-0.0016, 0.0070] | [-0.0055, 0.0081] |
| B | 5 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0029 [-0.0040, 0.0098] | [-0.0039, 0.0105] | [-0.0009, 0.0059] | [-0.0049, 0.0107] |
| B | 5 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0036 [-0.0038, 0.0119] | [-0.0037, 0.0124] | [0.0012, 0.0058] | [-0.0050, 0.0124] |
| B | 5 | mean_class | clipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0040 [-0.0004, 0.0085] | [-0.0001, 0.0083] | [0.0014, 0.0075] | [-0.0006, 0.0086] |
| B | 5 | mean_class | unclipped | norm_allsub_minus_v1 | allsub - v1 (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0035 [-0.0007, 0.0080] | [-0.0009, 0.0079] | [0.0003, 0.0075] | [-0.0014, 0.0083] |
| A | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN] | 0.0035 [-0.0031, 0.0098] | [-0.0030, 0.0096] | [0.0020, 0.0058] | [-0.0031, 0.0098] |
| A | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN_free] | 0.0028 [-0.0037, 0.0092] | [-0.0040, 0.0089] | [0.0009, 0.0061] | [-0.0041, 0.0093] |
| A | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=none] | 0.0030 [-0.0037, 0.0093] | [-0.0035, 0.0091] | [0.0017, 0.0050] | [-0.0038, 0.0094] |
| A | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN] | -0.0013 [-0.0076, 0.0055] | [-0.0080, 0.0055] | [-0.0046, 0.0059] | [-0.0085, 0.0060] |
| A | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | -0.0018 [-0.0085, 0.0050] | [-0.0086, 0.0050] | [-0.0050, 0.0069] | [-0.0095, 0.0054] |
| A | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | -0.0013 [-0.0076, 0.0055] | [-0.0080, 0.0055] | [-0.0046, 0.0059] | [-0.0085, 0.0060] |
| A | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN] | 0.0064 [-0.0010, 0.0137] | [-0.0004, 0.0131] | [-0.0029, 0.0152] | [-0.0008, 0.0129] |
| A | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN_free] | 0.0067 [-0.0017, 0.0146] | [-0.0013, 0.0141] | [-0.0028, 0.0169] | [-0.0017, 0.0138] |
| A | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=none] | 0.0060 [-0.0015, 0.0133] | [-0.0008, 0.0128] | [-0.0032, 0.0146] | [-0.0011, 0.0125] |
| A | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN] | 0.0029 [-0.0042, 0.0099] | [-0.0040, 0.0093] | [-0.0073, 0.0128] | [-0.0046, 0.0095] |
| A | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN_free] | 0.0025 [-0.0046, 0.0098] | [-0.0045, 0.0090] | [-0.0080, 0.0126] | [-0.0055, 0.0093] |
| A | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0030 [-0.0040, 0.0100] | [-0.0039, 0.0095] | [-0.0072, 0.0130] | [-0.0045, 0.0096] |
| A | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0249 [0.0159, 0.0348] | [0.0161, 0.0341] | [0.0156, 0.0297] | [0.0166, 0.0334] |
| A | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN | 0.0212 [0.0139, 0.0284] | [0.0147, 0.0280] | [0.0138, 0.0242] | [0.0128, 0.0290] |
| A | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN_free | 0.0212 [0.0139, 0.0283] | [0.0147, 0.0280] | [0.0137, 0.0243] | [0.0128, 0.0289] |
| A | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0213 [0.0139, 0.0285] | [0.0148, 0.0282] | [0.0142, 0.0240] | [0.0128, 0.0294] |
| A | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN] | 0.0120 [-0.0069, 0.0287] | [-0.0063, 0.0302] | [0.0040, 0.0281] | [-0.0087, 0.0332] |
| A | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN_free] | 0.0114 [-0.0047, 0.0273] | [-0.0056, 0.0277] | [0.0001, 0.0259] | [-0.0059, 0.0283] |
| A | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=none] | 0.0117 [-0.0073, 0.0283] | [-0.0067, 0.0299] | [0.0035, 0.0280] | [-0.0096, 0.0333] |
| A | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN] | 0.0123 [-0.0074, 0.0305] | [-0.0080, 0.0318] | [0.0060, 0.0198] | [-0.0072, 0.0320] |
| A | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | 0.0115 [-0.0073, 0.0290] | [-0.0086, 0.0313] | [0.0032, 0.0215] | [-0.0074, 0.0305] |
| A | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0124 [-0.0074, 0.0306] | [-0.0080, 0.0320] | [0.0062, 0.0199] | [-0.0071, 0.0321] |
| A | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN] | 0.0165 [-0.0015, 0.0339] | [-0.0016, 0.0336] | [-0.0035, 0.0507] | [-0.0043, 0.0372] |
| A | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN_free] | 0.0119 [-0.0033, 0.0262] | [-0.0035, 0.0261] | [-0.0047, 0.0389] | [-0.0046, 0.0301] |
| A | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=none] | 0.0166 [-0.0012, 0.0339] | [-0.0009, 0.0337] | [-0.0018, 0.0460] | [-0.0026, 0.0377] |
| A | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN] | 0.0139 [-0.0066, 0.0327] | [-0.0060, 0.0340] | [0.0022, 0.0338] | [-0.0051, 0.0329] |
| A | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN_free] | 0.0129 [-0.0058, 0.0303] | [-0.0058, 0.0316] | [-0.0013, 0.0373] | [-0.0054, 0.0320] |
| A | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0140 [-0.0065, 0.0330] | [-0.0058, 0.0342] | [0.0023, 0.0341] | [-0.0050, 0.0333] |
| A | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (ellipse + field) [allsub] | -0.0009 [-0.0166, 0.0145] | [-0.0164, 0.0141] | [-0.0192, 0.0109] | [-0.0174, 0.0174] |
| A | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN | 0.0063 [-0.0058, 0.0179] | [-0.0059, 0.0180] | [-0.0063, 0.0137] | [-0.0085, 0.0212] |
| A | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN_free | 0.0063 [-0.0060, 0.0184] | [-0.0061, 0.0184] | [-0.0066, 0.0139] | [-0.0092, 0.0213] |
| A | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0072 [-0.0059, 0.0201] | [-0.0055, 0.0207] | [-0.0073, 0.0164] | [-0.0105, 0.0237] |
| A | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN] | 0.0091 [0.0000, 0.0180] | [-0.0003, 0.0186] | [0.0041, 0.0197] | [-0.0012, 0.0194] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN] | 0.0091 [0.0001, 0.0181] | [-0.0003, 0.0186] | [0.0042, 0.0197] | [-0.0011, 0.0195] |
| A | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN_free] | 0.0096 [0.0013, 0.0178] | [0.0013, 0.0184] | [0.0029, 0.0192] | [0.0010, 0.0181] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN_free] | 0.0096 [0.0013, 0.0178] | [0.0013, 0.0184] | [0.0029, 0.0192] | [0.0010, 0.0181] |
| A | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=none] | 0.0089 [-0.0003, 0.0181] | [-0.0005, 0.0186] | [0.0038, 0.0196] | [-0.0016, 0.0193] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=none] | 0.0089 [-0.0002, 0.0182] | [-0.0004, 0.0186] | [0.0039, 0.0196] | [-0.0016, 0.0195] |
| A | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN] | 0.0087 [-0.0007, 0.0186] | [-0.0007, 0.0189] | [0.0061, 0.0152] | [-0.0001, 0.0184] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN] | 0.0083 [0.0007, 0.0161] | [0.0006, 0.0166] | [0.0041, 0.0168] | [0.0000, 0.0164] |
| A | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | 0.0092 [-0.0004, 0.0186] | [-0.0004, 0.0190] | [0.0049, 0.0166] | [0.0003, 0.0188] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | 0.0089 [0.0016, 0.0165] | [0.0013, 0.0168] | [0.0031, 0.0174] | [0.0014, 0.0167] |
| A | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0088 [-0.0006, 0.0187] | [-0.0006, 0.0190] | [0.0062, 0.0153] | [-0.0001, 0.0184] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0083 [0.0007, 0.0161] | [0.0006, 0.0167] | [0.0041, 0.0168] | [0.0000, 0.0164] |
| A | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN] | 0.0091 [0.0008, 0.0171] | [0.0004, 0.0175] | [-0.0002, 0.0259] | [-0.0008, 0.0194] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN] | 0.0091 [0.0008, 0.0171] | [0.0003, 0.0174] | [-0.0003, 0.0258] | [-0.0009, 0.0192] |
| A | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN_free] | 0.0070 [-0.0004, 0.0141] | [-0.0001, 0.0145] | [-0.0013, 0.0224] | [-0.0020, 0.0156] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN_free] | 0.0067 [-0.0007, 0.0138] | [-0.0003, 0.0144] | [-0.0018, 0.0219] | [-0.0023, 0.0151] |
| A | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=none] | 0.0089 [0.0005, 0.0171] | [-0.0001, 0.0172] | [-0.0014, 0.0258] | [-0.0013, 0.0195] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=none] | 0.0088 [0.0004, 0.0171] | [-0.0001, 0.0171] | [-0.0015, 0.0257] | [-0.0015, 0.0195] |
| A | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN] | 0.0088 [-0.0006, 0.0189] | [-0.0009, 0.0187] | [0.0029, 0.0255] | [0.0004, 0.0183] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN] | 0.0083 [0.0010, 0.0153] | [0.0011, 0.0154] | [0.0022, 0.0186] | [0.0016, 0.0159] |
| A | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN_free] | 0.0075 [-0.0011, 0.0168] | [-0.0012, 0.0168] | [0.0005, 0.0233] | [-0.0004, 0.0167] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN_free] | 0.0070 [0.0008, 0.0130] | [0.0008, 0.0136] | [0.0003, 0.0178] | [0.0006, 0.0137] |
| A | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0089 [-0.0006, 0.0190] | [-0.0008, 0.0188] | [0.0028, 0.0257] | [0.0004, 0.0184] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0084 [0.0010, 0.0153] | [0.0010, 0.0155] | [0.0021, 0.0187] | [0.0016, 0.0161] |
| A | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0013 [-0.0069, 0.0102] | [-0.0069, 0.0101] | [-0.0084, 0.0088] | [-0.0090, 0.0125] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0022 [-0.0067, 0.0122] | [-0.0067, 0.0120] | [-0.0061, 0.0088] | [-0.0085, 0.0140] |
| A | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN | 0.0012 [-0.0041, 0.0070] | [-0.0042, 0.0073] | [-0.0055, 0.0055] | [-0.0051, 0.0079] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN | 0.0012 [-0.0041, 0.0070] | [-0.0042, 0.0073] | [-0.0055, 0.0055] | [-0.0051, 0.0079] |
| A | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN_free | 0.0012 [-0.0042, 0.0069] | [-0.0044, 0.0072] | [-0.0057, 0.0054] | [-0.0052, 0.0079] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN_free | 0.0012 [-0.0042, 0.0069] | [-0.0044, 0.0072] | [-0.0057, 0.0054] | [-0.0052, 0.0079] |
| A | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0001 [-0.0058, 0.0060] | [-0.0059, 0.0063] | [-0.0071, 0.0045] | [-0.0072, 0.0078] |
| A | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0001 [-0.0058, 0.0060] | [-0.0059, 0.0063] | [-0.0071, 0.0045] | [-0.0072, 0.0078] |
| B | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN] | 0.0040 [-0.0028, 0.0107] | [-0.0027, 0.0110] | [0.0009, 0.0078] | [-0.0036, 0.0115] |
| B | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN_free] | 0.0034 [-0.0026, 0.0097] | [-0.0029, 0.0099] | [0.0013, 0.0073] | [-0.0031, 0.0097] |
| B | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=none] | 0.0035 [-0.0022, 0.0097] | [-0.0026, 0.0098] | [0.0021, 0.0061] | [-0.0032, 0.0099] |
| B | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN] | -0.0008 [-0.0069, 0.0053] | [-0.0069, 0.0058] | [-0.0042, 0.0066] | [-0.0082, 0.0065] |
| B | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | -0.0014 [-0.0078, 0.0046] | [-0.0076, 0.0053] | [-0.0047, 0.0074] | [-0.0088, 0.0057] |
| B | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | -0.0008 [-0.0069, 0.0053] | [-0.0069, 0.0058] | [-0.0042, 0.0066] | [-0.0082, 0.0065] |
| B | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN] | 0.0054 [-0.0028, 0.0132] | [-0.0025, 0.0135] | [-0.0042, 0.0168] | [-0.0028, 0.0131] |
| B | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN_free] | 0.0057 [-0.0026, 0.0136] | [-0.0023, 0.0138] | [-0.0040, 0.0174] | [-0.0026, 0.0135] |
| B | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=none] | 0.0052 [-0.0029, 0.0131] | [-0.0027, 0.0133] | [-0.0043, 0.0166] | [-0.0029, 0.0131] |
| B | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN] | 0.0012 [-0.0058, 0.0084] | [-0.0051, 0.0079] | [-0.0102, 0.0134] | [-0.0063, 0.0080] |
| B | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN_free] | 0.0008 [-0.0064, 0.0080] | [-0.0056, 0.0078] | [-0.0109, 0.0131] | [-0.0071, 0.0078] |
| B | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0013 [-0.0056, 0.0086] | [-0.0050, 0.0080] | [-0.0100, 0.0135] | [-0.0061, 0.0081] |
| B | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0265 [0.0179, 0.0362] | [0.0181, 0.0359] | [0.0161, 0.0310] | [0.0175, 0.0354] |
| B | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN | 0.0211 [0.0139, 0.0283] | [0.0144, 0.0276] | [0.0138, 0.0253] | [0.0132, 0.0292] |
| B | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN_free | 0.0212 [0.0139, 0.0283] | [0.0144, 0.0276] | [0.0139, 0.0253] | [0.0133, 0.0293] |
| B | 0 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0213 [0.0142, 0.0284] | [0.0146, 0.0278] | [0.0144, 0.0252] | [0.0133, 0.0296] |
| B | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN] | 0.0111 [-0.0058, 0.0294] | [-0.0066, 0.0278] | [0.0021, 0.0285] | [-0.0093, 0.0311] |
| B | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN_free] | 0.0111 [-0.0040, 0.0279] | [-0.0054, 0.0263] | [-0.0011, 0.0259] | [-0.0058, 0.0284] |
| B | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=none] | 0.0108 [-0.0062, 0.0292] | [-0.0074, 0.0280] | [0.0019, 0.0280] | [-0.0099, 0.0312] |
| B | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN] | 0.0116 [-0.0073, 0.0318] | [-0.0089, 0.0301] | [0.0056, 0.0200] | [-0.0067, 0.0295] |
| B | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | 0.0114 [-0.0070, 0.0316] | [-0.0086, 0.0293] | [0.0033, 0.0189] | [-0.0064, 0.0296] |
| B | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0117 [-0.0073, 0.0320] | [-0.0089, 0.0302] | [0.0057, 0.0202] | [-0.0066, 0.0296] |
| B | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN] | 0.0146 [-0.0026, 0.0307] | [-0.0023, 0.0330] | [-0.0021, 0.0532] | [-0.0043, 0.0348] |
| B | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN_free] | 0.0099 [-0.0049, 0.0237] | [-0.0045, 0.0248] | [-0.0041, 0.0441] | [-0.0059, 0.0273] |
| B | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=none] | 0.0152 [-0.0020, 0.0312] | [-0.0021, 0.0339] | [-0.0018, 0.0543] | [-0.0039, 0.0358] |
| B | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN] | 0.0108 [-0.0097, 0.0293] | [-0.0072, 0.0302] | [-0.0011, 0.0394] | [-0.0077, 0.0314] |
| B | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN_free] | 0.0088 [-0.0101, 0.0272] | [-0.0086, 0.0272] | [-0.0061, 0.0408] | [-0.0096, 0.0306] |
| B | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0110 [-0.0096, 0.0296] | [-0.0069, 0.0305] | [-0.0009, 0.0396] | [-0.0077, 0.0318] |
| B | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0001 [-0.0156, 0.0161] | [-0.0163, 0.0160] | [-0.0208, 0.0110] | [-0.0166, 0.0184] |
| B | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN | 0.0081 [-0.0038, 0.0201] | [-0.0043, 0.0200] | [-0.0075, 0.0155] | [-0.0080, 0.0242] |
| B | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN_free | 0.0082 [-0.0038, 0.0201] | [-0.0043, 0.0200] | [-0.0075, 0.0155] | [-0.0081, 0.0242] |
| B | 0 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0087 [-0.0043, 0.0217] | [-0.0042, 0.0213] | [-0.0091, 0.0172] | [-0.0088, 0.0276] |
| B | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN] | 0.0092 [0.0005, 0.0184] | [-0.0007, 0.0184] | [0.0038, 0.0205] | [-0.0004, 0.0194] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN] | 0.0092 [0.0005, 0.0185] | [-0.0006, 0.0184] | [0.0039, 0.0205] | [-0.0004, 0.0194] |
| B | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN_free] | 0.0097 [0.0018, 0.0181] | [0.0010, 0.0180] | [0.0028, 0.0206] | [0.0016, 0.0185] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=logN_free] | 0.0098 [0.0018, 0.0181] | [0.0010, 0.0180] | [0.0028, 0.0206] | [0.0016, 0.0185] |
| B | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=none] | 0.0090 [0.0002, 0.0184] | [-0.0009, 0.0182] | [0.0036, 0.0203] | [-0.0008, 0.0195] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field [allsub, gray, ln=none, area=none] | 0.0090 [0.0002, 0.0183] | [-0.0010, 0.0182] | [0.0037, 0.0203] | [-0.0008, 0.0195] |
| B | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN] | 0.0084 [-0.0001, 0.0180] | [-0.0016, 0.0179] | [0.0050, 0.0155] | [-0.0005, 0.0179] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN] | 0.0079 [0.0005, 0.0160] | [-0.0004, 0.0155] | [0.0033, 0.0169] | [0.0001, 0.0167] |
| B | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | 0.0092 [0.0008, 0.0182] | [-0.0003, 0.0183] | [0.0042, 0.0162] | [0.0007, 0.0190] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=logN_free] | 0.0087 [0.0019, 0.0162] | [0.0009, 0.0160] | [0.0023, 0.0175] | [0.0014, 0.0171] |
| B | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0085 [-0.0000, 0.0180] | [-0.0016, 0.0179] | [0.0051, 0.0156] | [-0.0005, 0.0180] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0080 [-0.0007, 0.0176] | [-0.0019, 0.0173] | [0.0043, 0.0156] | [-0.0012, 0.0174] |
| B | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN] | 0.0090 [0.0009, 0.0173] | [0.0008, 0.0177] | [-0.0007, 0.0222] | [0.0003, 0.0194] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN] | 0.0090 [0.0008, 0.0173] | [0.0007, 0.0177] | [-0.0008, 0.0222] | [0.0003, 0.0194] |
| B | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN_free] | 0.0065 [-0.0005, 0.0136] | [-0.0010, 0.0138] | [-0.0019, 0.0181] | [-0.0014, 0.0156] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=logN_free] | 0.0062 [-0.0006, 0.0134] | [-0.0012, 0.0137] | [-0.0020, 0.0181] | [-0.0018, 0.0152] |
| B | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=none] | 0.0089 [0.0008, 0.0171] | [0.0004, 0.0175] | [-0.0018, 0.0226] | [-0.0002, 0.0196] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field [allsub, gray, ln=none, area=none] | 0.0088 [0.0007, 0.0171] | [0.0004, 0.0175] | [-0.0019, 0.0226] | [-0.0003, 0.0196] |
| B | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN] | 0.0073 [-0.0001, 0.0142] | [-0.0001, 0.0150] | [0.0007, 0.0157] | [0.0009, 0.0151] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN] | 0.0033 [-0.0028, 0.0087] | [-0.0024, 0.0091] | [-0.0016, 0.0113] | [-0.0022, 0.0094] |
| B | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN_free] | 0.0054 [-0.0037, 0.0145] | [-0.0041, 0.0146] | [-0.0027, 0.0160] | [-0.0030, 0.0154] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=logN_free] | 0.0017 [-0.0035, 0.0066] | [-0.0036, 0.0071] | [-0.0025, 0.0085] | [-0.0034, 0.0074] |
| B | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0073 [-0.0000, 0.0144] | [-0.0000, 0.0151] | [0.0006, 0.0158] | [0.0009, 0.0153] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0033 [-0.0028, 0.0088] | [-0.0024, 0.0092] | [-0.0015, 0.0114] | [-0.0021, 0.0095] |
| B | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0018 [-0.0065, 0.0102] | [-0.0065, 0.0112] | [-0.0080, 0.0090] | [-0.0088, 0.0120] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0026 [-0.0065, 0.0117] | [-0.0062, 0.0124] | [-0.0060, 0.0090] | [-0.0087, 0.0135] |
| B | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN | 0.0017 [-0.0037, 0.0074] | [-0.0036, 0.0075] | [-0.0057, 0.0062] | [-0.0051, 0.0084] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN | 0.0017 [-0.0037, 0.0074] | [-0.0036, 0.0075] | [-0.0057, 0.0062] | [-0.0051, 0.0084] |
| B | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN_free | 0.0016 [-0.0041, 0.0074] | [-0.0038, 0.0076] | [-0.0056, 0.0061] | [-0.0055, 0.0087] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] + logN_free | 0.0016 [-0.0040, 0.0074] | [-0.0038, 0.0076] | [-0.0056, 0.0061] | [-0.0055, 0.0087] |
| B | 0 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0008 [-0.0049, 0.0068] | [-0.0046, 0.0069] | [-0.0068, 0.0054] | [-0.0069, 0.0086] |
| B | 0 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0005 [-0.0053, 0.0064] | [-0.0049, 0.0066] | [-0.0075, 0.0054] | [-0.0074, 0.0083] |
| B | 1 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | -0.0006 [-0.0080, 0.0069] | [-0.0082, 0.0070] | [-0.0022, 0.0041] | [-0.0088, 0.0072] |
| B | 1 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0013 [-0.0057, 0.0085] | [-0.0050, 0.0080] | [-0.0102, 0.0137] | [-0.0060, 0.0081] |
| B | 1 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0265 [0.0179, 0.0363] | [0.0182, 0.0360] | [0.0163, 0.0310] | [0.0175, 0.0354] |
| B | 1 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0214 [0.0143, 0.0285] | [0.0146, 0.0279] | [0.0143, 0.0253] | [0.0133, 0.0297] |
| B | 1 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0116 [-0.0076, 0.0326] | [-0.0089, 0.0300] | [0.0058, 0.0200] | [-0.0069, 0.0295] |
| B | 1 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0113 [-0.0094, 0.0300] | [-0.0071, 0.0306] | [-0.0006, 0.0405] | [-0.0079, 0.0321] |
| B | 1 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0005 [-0.0159, 0.0167] | [-0.0157, 0.0166] | [-0.0230, 0.0129] | [-0.0155, 0.0187] |
| B | 1 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0093 [-0.0038, 0.0225] | [-0.0039, 0.0222] | [-0.0088, 0.0178] | [-0.0084, 0.0284] |
| B | 1 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0086 [-0.0001, 0.0181] | [-0.0016, 0.0181] | [0.0051, 0.0158] | [-0.0004, 0.0180] |
| B | 1 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0081 [-0.0006, 0.0177] | [-0.0018, 0.0174] | [0.0043, 0.0158] | [-0.0011, 0.0177] |
| B | 1 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0073 [-0.0001, 0.0144] | [-0.0001, 0.0152] | [0.0004, 0.0159] | [0.0007, 0.0152] |
| B | 1 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0034 [-0.0027, 0.0089] | [-0.0024, 0.0094] | [-0.0016, 0.0118] | [-0.0021, 0.0096] |
| B | 1 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0019 [-0.0064, 0.0104] | [-0.0064, 0.0114] | [-0.0079, 0.0090] | [-0.0088, 0.0122] |
| B | 1 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0027 [-0.0064, 0.0119] | [-0.0062, 0.0126] | [-0.0059, 0.0090] | [-0.0087, 0.0137] |
| B | 1 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0009 [-0.0049, 0.0069] | [-0.0046, 0.0070] | [-0.0067, 0.0055] | [-0.0068, 0.0086] |
| B | 1 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0006 [-0.0053, 0.0066] | [-0.0049, 0.0067] | [-0.0074, 0.0054] | [-0.0074, 0.0083] |
| B | 5 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | -0.0008 [-0.0087, 0.0067] | [-0.0082, 0.0071] | [-0.0021, 0.0041] | [-0.0087, 0.0068] |
| B | 5 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0011 [-0.0059, 0.0083] | [-0.0052, 0.0077] | [-0.0108, 0.0140] | [-0.0064, 0.0079] |
| B | 5 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0262 [0.0177, 0.0360] | [0.0179, 0.0358] | [0.0160, 0.0308] | [0.0172, 0.0351] |
| B | 5 | presence | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0212 [0.0141, 0.0282] | [0.0143, 0.0273] | [0.0134, 0.0247] | [0.0129, 0.0300] |
| B | 5 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0121 [-0.0082, 0.0336] | [-0.0081, 0.0305] | [0.0047, 0.0213] | [-0.0065, 0.0306] |
| B | 5 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0106 [-0.0094, 0.0290] | [-0.0084, 0.0299] | [-0.0012, 0.0399] | [-0.0084, 0.0323] |
| B | 5 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0008 [-0.0152, 0.0171] | [-0.0156, 0.0172] | [-0.0199, 0.0116] | [-0.0158, 0.0196] |
| B | 5 | binary_class | - | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0091 [-0.0038, 0.0221] | [-0.0039, 0.0219] | [-0.0086, 0.0176] | [-0.0087, 0.0280] |
| B | 5 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0088 [0.0004, 0.0189] | [-0.0017, 0.0180] | [0.0050, 0.0168] | [-0.0002, 0.0183] |
| B | 5 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | convnext_tiny field+target [allsub, gray, ln=none, area=none] | 0.0083 [0.0007, 0.0165] | [-0.0005, 0.0160] | [0.0034, 0.0180] | [0.0004, 0.0172] |
| B | 5 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0071 [-0.0004, 0.0139] | [-0.0003, 0.0151] | [0.0005, 0.0154] | [0.0005, 0.0152] |
| B | 5 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | resnet18 field+target [allsub, gray, ln=none, area=none] | 0.0034 [-0.0026, 0.0089] | [-0.0025, 0.0094] | [-0.0014, 0.0114] | [-0.0019, 0.0097] |
| B | 5 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0023 [-0.0062, 0.0107] | [-0.0064, 0.0118] | [-0.0074, 0.0093] | [-0.0086, 0.0127] |
| B | 5 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (ellipse + field) [allsub] | 0.0030 [-0.0061, 0.0122] | [-0.0058, 0.0131] | [-0.0054, 0.0092] | [-0.0086, 0.0142] |
| B | 5 | mean_class | clipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0010 [-0.0048, 0.0068] | [-0.0044, 0.0070] | [-0.0064, 0.0054] | [-0.0066, 0.0083] |
| B | 5 | mean_class | unclipped | norm_allsub_minus_nosub | allsub - nosub (primary - comparison) | brightness-only (field only, ellipse-free) [allsub] | 0.0007 [-0.0052, 0.0064] | [-0.0047, 0.0067] | [-0.0071, 0.0054] | [-0.0070, 0.0083] |
| A | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (ellipse + field) [nosub] | 0.0047 [-0.0003, 0.0095] | [-0.0005, 0.0095] | [0.0033, 0.0056] | [-0.0009, 0.0104] |
| A | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] + logN | 0.0025 [-0.0014, 0.0066] | [-0.0013, 0.0064] | [-0.0006, 0.0039] | [-0.0014, 0.0069] |
| A | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] + logN_free | 0.0026 [-0.0014, 0.0067] | [-0.0013, 0.0064] | [-0.0005, 0.0040] | [-0.0013, 0.0069] |
| A | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] | 0.0023 [-0.0017, 0.0065] | [-0.0017, 0.0062] | [-0.0011, 0.0037] | [-0.0017, 0.0067] |
| A | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=logN] | -0.0006 [-0.0060, 0.0043] | [-0.0060, 0.0047] | [-0.0069, 0.0034] | [-0.0053, 0.0049] |
| A | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=logN_free] | -0.0001 [-0.0056, 0.0050] | [-0.0054, 0.0053] | [-0.0066, 0.0041] | [-0.0047, 0.0056] |
| A | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=none] | -0.0008 [-0.0061, 0.0042] | [-0.0061, 0.0046] | [-0.0070, 0.0032] | [-0.0055, 0.0048] |
| A | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=logN] | 0.0030 [-0.0023, 0.0079] | [-0.0018, 0.0079] | [-0.0044, 0.0060] | [-0.0017, 0.0082] |
| A | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=logN_free] | 0.0034 [-0.0018, 0.0083] | [-0.0014, 0.0084] | [-0.0043, 0.0066] | [-0.0014, 0.0090] |
| A | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=none] | 0.0030 [-0.0023, 0.0079] | [-0.0018, 0.0079] | [-0.0044, 0.0060] | [-0.0017, 0.0082] |
| A | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=logN] | -0.0025 [-0.0088, 0.0035] | [-0.0081, 0.0035] | [-0.0070, 0.0017] | [-0.0076, 0.0031] |
| A | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=logN_free] | -0.0027 [-0.0090, 0.0034] | [-0.0084, 0.0034] | [-0.0074, 0.0017] | [-0.0077, 0.0029] |
| A | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=none] | -0.0025 [-0.0087, 0.0036] | [-0.0081, 0.0035] | [-0.0069, 0.0017] | [-0.0075, 0.0031] |
| A | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=logN] | -0.0000 [-0.0056, 0.0054] | [-0.0047, 0.0052] | [-0.0051, 0.0050] | [-0.0045, 0.0053] |
| A | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=logN_free] | 0.0003 [-0.0054, 0.0058] | [-0.0044, 0.0057] | [-0.0048, 0.0057] | [-0.0043, 0.0059] |
| A | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=none] | -0.0001 [-0.0057, 0.0053] | [-0.0049, 0.0051] | [-0.0051, 0.0048] | [-0.0046, 0.0052] |
| A | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (ellipse + field) [nosub] | 0.0055 [-0.0060, 0.0178] | [-0.0069, 0.0171] | [-0.0025, 0.0192] | [-0.0102, 0.0197] |
| A | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] + logN | 0.0065 [-0.0023, 0.0152] | [-0.0019, 0.0149] | [0.0020, 0.0162] | [-0.0030, 0.0164] |
| A | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] + logN_free | 0.0065 [-0.0025, 0.0152] | [-0.0022, 0.0150] | [0.0018, 0.0155] | [-0.0033, 0.0167] |
| A | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] | 0.0047 [-0.0061, 0.0160] | [-0.0064, 0.0156] | [-0.0015, 0.0163] | [-0.0080, 0.0174] |
| A | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=logN] | -0.0024 [-0.0139, 0.0091] | [-0.0145, 0.0097] | [-0.0127, 0.0031] | [-0.0147, 0.0102] |
| A | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=logN_free] | -0.0032 [-0.0145, 0.0079] | [-0.0146, 0.0083] | [-0.0139, 0.0031] | [-0.0144, 0.0089] |
| A | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=none] | -0.0023 [-0.0139, 0.0092] | [-0.0143, 0.0100] | [-0.0129, 0.0032] | [-0.0147, 0.0104] |
| A | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=logN] | -0.0015 [-0.0169, 0.0133] | [-0.0170, 0.0135] | [-0.0098, 0.0059] | [-0.0159, 0.0131] |
| A | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=logN_free] | -0.0011 [-0.0168, 0.0137] | [-0.0165, 0.0135] | [-0.0113, 0.0074] | [-0.0149, 0.0137] |
| A | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=none] | -0.0015 [-0.0170, 0.0133] | [-0.0170, 0.0134] | [-0.0097, 0.0058] | [-0.0160, 0.0130] |
| A | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=logN] | -0.0045 [-0.0174, 0.0081] | [-0.0173, 0.0086] | [-0.0253, 0.0076] | [-0.0176, 0.0083] |
| A | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=logN_free] | -0.0052 [-0.0169, 0.0058] | [-0.0168, 0.0068] | [-0.0252, 0.0065] | [-0.0172, 0.0067] |
| A | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=none] | -0.0045 [-0.0175, 0.0083] | [-0.0175, 0.0087] | [-0.0254, 0.0078] | [-0.0175, 0.0086] |
| A | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=logN] | -0.0043 [-0.0196, 0.0119] | [-0.0204, 0.0119] | [-0.0176, 0.0058] | [-0.0221, 0.0121] |
| A | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=logN_free] | -0.0045 [-0.0193, 0.0112] | [-0.0207, 0.0106] | [-0.0177, 0.0072] | [-0.0214, 0.0110] |
| A | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=none] | -0.0043 [-0.0196, 0.0119] | [-0.0204, 0.0119] | [-0.0175, 0.0056] | [-0.0221, 0.0122] |
| A | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (ellipse + field) [nosub] | 0.0011 [-0.0038, 0.0054] | [-0.0035, 0.0062] | [-0.0036, 0.0074] | [-0.0058, 0.0072] |
| A | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (ellipse + field) [nosub] | 0.0011 [-0.0039, 0.0054] | [-0.0035, 0.0062] | [-0.0037, 0.0074] | [-0.0058, 0.0072] |
| A | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] + logN | 0.0035 [-0.0005, 0.0071] | [-0.0001, 0.0075] | [0.0004, 0.0101] | [-0.0010, 0.0082] |
| A | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] + logN | 0.0035 [-0.0005, 0.0071] | [-0.0001, 0.0075] | [0.0004, 0.0101] | [-0.0010, 0.0082] |
| A | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] + logN_free | 0.0036 [-0.0005, 0.0071] | [-0.0001, 0.0077] | [0.0004, 0.0102] | [-0.0009, 0.0082] |
| A | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] + logN_free | 0.0036 [-0.0005, 0.0071] | [-0.0001, 0.0077] | [0.0004, 0.0102] | [-0.0009, 0.0082] |
| A | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] | 0.0033 [-0.0018, 0.0084] | [-0.0016, 0.0084] | [-0.0000, 0.0107] | [-0.0027, 0.0093] |
| A | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] | 0.0033 [-0.0018, 0.0084] | [-0.0016, 0.0084] | [-0.0000, 0.0107] | [-0.0027, 0.0093] |
| A | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=logN] | -0.0030 [-0.0097, 0.0037] | [-0.0097, 0.0034] | [-0.0129, 0.0017] | [-0.0098, 0.0040] |
| A | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=logN] | -0.0033 [-0.0096, 0.0032] | [-0.0099, 0.0028] | [-0.0129, 0.0011] | [-0.0096, 0.0030] |
| A | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=logN_free] | -0.0036 [-0.0095, 0.0028] | [-0.0101, 0.0023] | [-0.0132, 0.0023] | [-0.0095, 0.0026] |
| A | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=logN_free] | -0.0036 [-0.0095, 0.0028] | [-0.0101, 0.0023] | [-0.0132, 0.0022] | [-0.0096, 0.0026] |
| A | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=none] | -0.0029 [-0.0096, 0.0038] | [-0.0096, 0.0036] | [-0.0130, 0.0018] | [-0.0097, 0.0042] |
| A | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=none] | -0.0030 [-0.0092, 0.0037] | [-0.0098, 0.0030] | [-0.0130, 0.0016] | [-0.0094, 0.0034] |
| A | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=logN] | -0.0018 [-0.0103, 0.0066] | [-0.0105, 0.0069] | [-0.0082, 0.0006] | [-0.0101, 0.0064] |
| A | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=logN] | -0.0017 [-0.0074, 0.0040] | [-0.0077, 0.0041] | [-0.0087, 0.0015] | [-0.0074, 0.0045] |
| A | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=logN_free] | -0.0018 [-0.0101, 0.0063] | [-0.0106, 0.0065] | [-0.0072, 0.0010] | [-0.0096, 0.0065] |
| A | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=logN_free] | -0.0018 [-0.0076, 0.0037] | [-0.0077, 0.0039] | [-0.0077, 0.0018] | [-0.0075, 0.0044] |
| A | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=none] | -0.0019 [-0.0104, 0.0066] | [-0.0105, 0.0069] | [-0.0083, 0.0006] | [-0.0102, 0.0064] |
| A | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=none] | -0.0017 [-0.0074, 0.0040] | [-0.0077, 0.0041] | [-0.0087, 0.0015] | [-0.0074, 0.0045] |
| A | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=logN] | -0.0045 [-0.0111, 0.0019] | [-0.0109, 0.0018] | [-0.0161, 0.0014] | [-0.0114, 0.0030] |
| A | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=logN] | -0.0047 [-0.0112, 0.0018] | [-0.0110, 0.0017] | [-0.0164, 0.0012] | [-0.0114, 0.0029] |
| A | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=logN_free] | -0.0050 [-0.0110, 0.0010] | [-0.0111, 0.0008] | [-0.0138, 0.0004] | [-0.0114, 0.0018] |
| A | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=logN_free] | -0.0048 [-0.0107, 0.0005] | [-0.0108, 0.0008] | [-0.0187, 0.0017] | [-0.0113, 0.0017] |
| A | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=none] | -0.0044 [-0.0111, 0.0022] | [-0.0108, 0.0021] | [-0.0166, 0.0016] | [-0.0114, 0.0032] |
| A | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=none] | -0.0045 [-0.0111, 0.0020] | [-0.0108, 0.0016] | [-0.0224, 0.0036] | [-0.0120, 0.0027] |
| A | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=logN] | -0.0042 [-0.0118, 0.0032] | [-0.0117, 0.0033] | [-0.0164, -0.0002] | [-0.0113, 0.0031] |
| A | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=logN] | -0.0044 [-0.0099, 0.0012] | [-0.0101, 0.0011] | [-0.0117, 0.0000] | [-0.0102, 0.0019] |
| A | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=logN_free] | -0.0042 [-0.0114, 0.0028] | [-0.0112, 0.0029] | [-0.0137, 0.0004] | [-0.0112, 0.0032] |
| A | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=logN_free] | -0.0043 [-0.0095, 0.0007] | [-0.0095, 0.0008] | [-0.0108, -0.0003] | [-0.0097, 0.0017] |
| A | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=none] | -0.0043 [-0.0118, 0.0032] | [-0.0116, 0.0033] | [-0.0166, -0.0002] | [-0.0114, 0.0031] |
| A | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=none] | -0.0044 [-0.0099, 0.0013] | [-0.0101, 0.0012] | [-0.0117, 0.0000] | [-0.0102, 0.0020] |
| B | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (ellipse + field) [nosub] | 0.0037 [-0.0014, 0.0088] | [-0.0014, 0.0089] | [0.0015, 0.0052] | [-0.0020, 0.0094] |
| B | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] + logN | 0.0018 [-0.0022, 0.0058] | [-0.0020, 0.0055] | [-0.0012, 0.0038] | [-0.0026, 0.0065] |
| B | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] + logN_free | 0.0017 [-0.0022, 0.0057] | [-0.0021, 0.0054] | [-0.0013, 0.0037] | [-0.0026, 0.0065] |
| B | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] | 0.0013 [-0.0027, 0.0055] | [-0.0024, 0.0052] | [-0.0016, 0.0033] | [-0.0030, 0.0060] |
| B | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=logN] | -0.0007 [-0.0059, 0.0041] | [-0.0060, 0.0044] | [-0.0067, 0.0029] | [-0.0059, 0.0043] |
| B | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=logN_free] | -0.0001 [-0.0052, 0.0048] | [-0.0056, 0.0049] | [-0.0064, 0.0036] | [-0.0054, 0.0047] |
| B | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=none] | -0.0007 [-0.0060, 0.0041] | [-0.0061, 0.0044] | [-0.0067, 0.0028] | [-0.0061, 0.0043] |
| B | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=logN] | 0.0027 [-0.0020, 0.0076] | [-0.0021, 0.0074] | [-0.0047, 0.0057] | [-0.0025, 0.0076] |
| B | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=logN_free] | 0.0031 [-0.0014, 0.0081] | [-0.0017, 0.0078] | [-0.0046, 0.0062] | [-0.0022, 0.0083] |
| B | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=none] | 0.0027 [-0.0020, 0.0076] | [-0.0022, 0.0074] | [-0.0047, 0.0056] | [-0.0025, 0.0076] |
| B | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=logN] | -0.0018 [-0.0080, 0.0038] | [-0.0074, 0.0042] | [-0.0069, 0.0026] | [-0.0069, 0.0034] |
| B | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=logN_free] | -0.0020 [-0.0082, 0.0036] | [-0.0077, 0.0041] | [-0.0073, 0.0025] | [-0.0071, 0.0034] |
| B | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=none] | -0.0018 [-0.0079, 0.0038] | [-0.0073, 0.0042] | [-0.0068, 0.0026] | [-0.0068, 0.0034] |
| B | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=logN] | 0.0007 [-0.0047, 0.0058] | [-0.0045, 0.0062] | [-0.0050, 0.0054] | [-0.0045, 0.0059] |
| B | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=logN_free] | 0.0011 [-0.0045, 0.0063] | [-0.0041, 0.0067] | [-0.0048, 0.0063] | [-0.0041, 0.0065] |
| B | 0 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=none] | 0.0007 [-0.0048, 0.0057] | [-0.0045, 0.0061] | [-0.0050, 0.0053] | [-0.0046, 0.0058] |
| B | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (ellipse + field) [nosub] | 0.0043 [-0.0070, 0.0160] | [-0.0073, 0.0168] | [-0.0037, 0.0184] | [-0.0116, 0.0177] |
| B | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] + logN | 0.0057 [-0.0022, 0.0142] | [-0.0023, 0.0140] | [0.0014, 0.0177] | [-0.0041, 0.0157] |
| B | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] + logN_free | 0.0058 [-0.0021, 0.0142] | [-0.0023, 0.0139] | [0.0014, 0.0176] | [-0.0041, 0.0157] |
| B | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] | 0.0038 [-0.0065, 0.0143] | [-0.0063, 0.0141] | [-0.0021, 0.0199] | [-0.0087, 0.0166] |
| B | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=logN] | -0.0027 [-0.0151, 0.0086] | [-0.0140, 0.0093] | [-0.0160, 0.0026] | [-0.0147, 0.0105] |
| B | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=logN_free] | -0.0036 [-0.0151, 0.0076] | [-0.0143, 0.0085] | [-0.0158, 0.0023] | [-0.0154, 0.0090] |
| B | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=none] | -0.0025 [-0.0150, 0.0087] | [-0.0139, 0.0095] | [-0.0160, 0.0028] | [-0.0145, 0.0108] |
| B | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=logN] | -0.0023 [-0.0190, 0.0138] | [-0.0171, 0.0138] | [-0.0125, 0.0055] | [-0.0157, 0.0115] |
| B | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=logN_free] | -0.0020 [-0.0182, 0.0138] | [-0.0163, 0.0144] | [-0.0126, 0.0067] | [-0.0152, 0.0119] |
| B | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=none] | -0.0023 [-0.0190, 0.0138] | [-0.0171, 0.0137] | [-0.0125, 0.0054] | [-0.0158, 0.0115] |
| B | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=logN] | -0.0037 [-0.0163, 0.0088] | [-0.0159, 0.0080] | [-0.0305, 0.0079] | [-0.0169, 0.0099] |
| B | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=logN_free] | -0.0045 [-0.0158, 0.0071] | [-0.0157, 0.0060] | [-0.0290, 0.0067] | [-0.0170, 0.0083] |
| B | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=none] | -0.0036 [-0.0165, 0.0090] | [-0.0160, 0.0082] | [-0.0308, 0.0081] | [-0.0169, 0.0100] |
| B | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=logN] | -0.0025 [-0.0181, 0.0144] | [-0.0190, 0.0125] | [-0.0204, 0.0058] | [-0.0195, 0.0139] |
| B | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=logN_free] | -0.0027 [-0.0178, 0.0135] | [-0.0190, 0.0115] | [-0.0186, 0.0074] | [-0.0188, 0.0133] |
| B | 0 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=none] | -0.0025 [-0.0180, 0.0144] | [-0.0191, 0.0125] | [-0.0206, 0.0058] | [-0.0196, 0.0138] |
| B | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (ellipse + field) [nosub] | 0.0007 [-0.0043, 0.0053] | [-0.0041, 0.0055] | [-0.0034, 0.0068] | [-0.0052, 0.0067] |
| B | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (ellipse + field) [nosub] | 0.0007 [-0.0043, 0.0053] | [-0.0041, 0.0055] | [-0.0035, 0.0068] | [-0.0052, 0.0067] |
| B | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] + logN | 0.0033 [-0.0008, 0.0074] | [-0.0006, 0.0075] | [0.0004, 0.0076] | [-0.0010, 0.0077] |
| B | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] + logN | 0.0032 [-0.0011, 0.0073] | [-0.0009, 0.0074] | [0.0004, 0.0071] | [-0.0011, 0.0075] |
| B | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] + logN_free | 0.0034 [-0.0006, 0.0075] | [-0.0003, 0.0075] | [0.0009, 0.0074] | [-0.0010, 0.0079] |
| B | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] + logN_free | 0.0032 [-0.0009, 0.0073] | [-0.0007, 0.0073] | [0.0008, 0.0069] | [-0.0011, 0.0076] |
| B | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] | 0.0030 [-0.0024, 0.0085] | [-0.0022, 0.0080] | [-0.0003, 0.0083] | [-0.0027, 0.0090] |
| B | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] | 0.0027 [-0.0027, 0.0083] | [-0.0026, 0.0077] | [-0.0004, 0.0078] | [-0.0030, 0.0087] |
| B | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=logN] | -0.0031 [-0.0099, 0.0033] | [-0.0094, 0.0031] | [-0.0084, 0.0008] | [-0.0095, 0.0034] |
| B | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=logN] | -0.0034 [-0.0096, 0.0025] | [-0.0093, 0.0023] | [-0.0109, 0.0004] | [-0.0094, 0.0024] |
| B | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=logN_free] | -0.0039 [-0.0098, 0.0018] | [-0.0094, 0.0019] | [-0.0104, 0.0014] | [-0.0099, 0.0017] |
| B | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=logN_free] | -0.0039 [-0.0099, 0.0017] | [-0.0094, 0.0018] | [-0.0104, 0.0013] | [-0.0100, 0.0017] |
| B | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=none] | -0.0030 [-0.0098, 0.0037] | [-0.0093, 0.0033] | [-0.0082, 0.0009] | [-0.0095, 0.0034] |
| B | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field [nosub, gray, ln=none, area=none] | -0.0032 [-0.0095, 0.0027] | [-0.0090, 0.0027] | [-0.0108, 0.0007] | [-0.0095, 0.0027] |
| B | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=logN] | -0.0023 [-0.0111, 0.0052] | [-0.0106, 0.0057] | [-0.0074, 0.0003] | [-0.0101, 0.0055] |
| B | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=logN] | -0.0021 [-0.0081, 0.0037] | [-0.0081, 0.0033] | [-0.0067, 0.0007] | [-0.0080, 0.0030] |
| B | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=logN_free] | -0.0023 [-0.0111, 0.0051] | [-0.0104, 0.0056] | [-0.0066, 0.0002] | [-0.0101, 0.0055] |
| B | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=logN_free] | -0.0022 [-0.0082, 0.0033] | [-0.0079, 0.0033] | [-0.0074, 0.0008] | [-0.0080, 0.0028] |
| B | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=none] | -0.0023 [-0.0111, 0.0052] | [-0.0107, 0.0057] | [-0.0075, 0.0003] | [-0.0101, 0.0055] |
| B | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=none] | -0.0021 [-0.0098, 0.0049] | [-0.0095, 0.0048] | [-0.0068, 0.0002] | [-0.0086, 0.0045] |
| B | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=logN] | -0.0048 [-0.0112, 0.0016] | [-0.0117, 0.0018] | [-0.0138, 0.0005] | [-0.0133, 0.0026] |
| B | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=logN] | -0.0050 [-0.0113, 0.0016] | [-0.0118, 0.0019] | [-0.0138, 0.0003] | [-0.0133, 0.0024] |
| B | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=logN_free] | -0.0052 [-0.0110, 0.0001] | [-0.0112, 0.0007] | [-0.0145, 0.0015] | [-0.0118, 0.0006] |
| B | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=logN_free] | -0.0050 [-0.0108, 0.0002] | [-0.0110, 0.0011] | [-0.0145, 0.0016] | [-0.0117, 0.0008] |
| B | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=none] | -0.0047 [-0.0112, 0.0018] | [-0.0117, 0.0020] | [-0.0139, 0.0007] | [-0.0134, 0.0029] |
| B | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field [nosub, gray, ln=none, area=none] | -0.0048 [-0.0108, 0.0012] | [-0.0116, 0.0020] | [-0.0160, 0.0038] | [-0.0125, 0.0020] |
| B | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=logN] | -0.0043 [-0.0098, 0.0012] | [-0.0100, 0.0014] | [-0.0114, 0.0003] | [-0.0114, 0.0023] |
| B | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=logN] | -0.0017 [-0.0077, 0.0045] | [-0.0082, 0.0042] | [-0.0111, 0.0051] | [-0.0092, 0.0056] |
| B | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=logN_free] | -0.0043 [-0.0115, 0.0025] | [-0.0119, 0.0030] | [-0.0118, 0.0004] | [-0.0125, 0.0032] |
| B | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=logN_free] | -0.0030 [-0.0063, 0.0004] | [-0.0066, 0.0002] | [-0.0089, 0.0005] | [-0.0072, 0.0007] |
| B | 0 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=none] | -0.0043 [-0.0098, 0.0013] | [-0.0101, 0.0015] | [-0.0115, 0.0003] | [-0.0114, 0.0023] |
| B | 0 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=none] | -0.0016 [-0.0074, 0.0045] | [-0.0079, 0.0042] | [-0.0107, 0.0051] | [-0.0091, 0.0056] |
| B | 1 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (ellipse + field) [nosub] | 0.0036 [-0.0016, 0.0088] | [-0.0015, 0.0089] | [0.0014, 0.0052] | [-0.0020, 0.0093] |
| B | 1 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] | 0.0014 [-0.0027, 0.0055] | [-0.0025, 0.0052] | [-0.0017, 0.0034] | [-0.0030, 0.0061] |
| B | 1 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=none] | 0.0026 [-0.0032, 0.0085] | [-0.0035, 0.0087] | [-0.0038, 0.0061] | [-0.0032, 0.0082] |
| B | 1 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=none] | 0.0007 [-0.0048, 0.0057] | [-0.0045, 0.0061] | [-0.0051, 0.0054] | [-0.0045, 0.0058] |
| B | 1 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (ellipse + field) [nosub] | 0.0041 [-0.0077, 0.0161] | [-0.0081, 0.0167] | [-0.0053, 0.0207] | [-0.0123, 0.0173] |
| B | 1 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] | 0.0037 [-0.0067, 0.0142] | [-0.0065, 0.0140] | [-0.0023, 0.0201] | [-0.0088, 0.0166] |
| B | 1 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=none] | -0.0024 [-0.0188, 0.0139] | [-0.0172, 0.0136] | [-0.0129, 0.0055] | [-0.0158, 0.0113] |
| B | 1 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=none] | -0.0034 [-0.0193, 0.0138] | [-0.0197, 0.0119] | [-0.0221, 0.0051] | [-0.0211, 0.0135] |
| B | 1 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (ellipse + field) [nosub] | 0.0006 [-0.0045, 0.0053] | [-0.0043, 0.0054] | [-0.0033, 0.0067] | [-0.0053, 0.0066] |
| B | 1 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (ellipse + field) [nosub] | 0.0006 [-0.0045, 0.0053] | [-0.0043, 0.0054] | [-0.0033, 0.0067] | [-0.0053, 0.0066] |
| B | 1 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] | 0.0030 [-0.0024, 0.0086] | [-0.0022, 0.0081] | [-0.0002, 0.0083] | [-0.0027, 0.0091] |
| B | 1 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] | 0.0027 [-0.0027, 0.0084] | [-0.0026, 0.0078] | [-0.0004, 0.0078] | [-0.0030, 0.0088] |
| B | 1 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=none] | -0.0025 [-0.0110, 0.0051] | [-0.0109, 0.0056] | [-0.0078, 0.0003] | [-0.0102, 0.0053] |
| B | 1 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=none] | -0.0022 [-0.0098, 0.0049] | [-0.0096, 0.0047] | [-0.0069, -0.0000] | [-0.0087, 0.0044] |
| B | 1 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=none] | -0.0045 [-0.0101, 0.0012] | [-0.0103, 0.0012] | [-0.0117, 0.0004] | [-0.0116, 0.0022] |
| B | 1 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=none] | -0.0017 [-0.0074, 0.0044] | [-0.0080, 0.0041] | [-0.0108, 0.0049] | [-0.0094, 0.0056] |
| B | 5 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (ellipse + field) [nosub] | 0.0039 [-0.0013, 0.0090] | [-0.0013, 0.0091] | [0.0017, 0.0054] | [-0.0018, 0.0095] |
| B | 5 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] | 0.0014 [-0.0027, 0.0055] | [-0.0024, 0.0052] | [-0.0017, 0.0034] | [-0.0030, 0.0060] |
| B | 5 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=none] | 0.0026 [-0.0031, 0.0086] | [-0.0033, 0.0088] | [-0.0032, 0.0058] | [-0.0031, 0.0082] |
| B | 5 | presence | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=none] | 0.0008 [-0.0046, 0.0059] | [-0.0044, 0.0062] | [-0.0051, 0.0058] | [-0.0040, 0.0059] |
| B | 5 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (ellipse + field) [nosub] | 0.0041 [-0.0071, 0.0158] | [-0.0077, 0.0164] | [-0.0036, 0.0178] | [-0.0117, 0.0174] |
| B | 5 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] | 0.0038 [-0.0065, 0.0140] | [-0.0061, 0.0138] | [-0.0020, 0.0195] | [-0.0082, 0.0165] |
| B | 5 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=none] | -0.0030 [-0.0190, 0.0131] | [-0.0177, 0.0136] | [-0.0134, 0.0046] | [-0.0164, 0.0112] |
| B | 5 | binary_class | - | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=none] | -0.0032 [-0.0184, 0.0136] | [-0.0192, 0.0124] | [-0.0213, 0.0047] | [-0.0198, 0.0129] |
| B | 5 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (ellipse + field) [nosub] | 0.0006 [-0.0045, 0.0052] | [-0.0042, 0.0054] | [-0.0031, 0.0066] | [-0.0052, 0.0065] |
| B | 5 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (ellipse + field) [nosub] | 0.0006 [-0.0045, 0.0052] | [-0.0042, 0.0054] | [-0.0031, 0.0066] | [-0.0052, 0.0065] |
| B | 5 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] | 0.0030 [-0.0023, 0.0086] | [-0.0019, 0.0080] | [-0.0000, 0.0081] | [-0.0025, 0.0090] |
| B | 5 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | brightness-only (field only, ellipse-free) [nosub] | 0.0028 [-0.0026, 0.0083] | [-0.0022, 0.0077] | [-0.0001, 0.0076] | [-0.0027, 0.0087] |
| B | 5 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=none] | -0.0028 [-0.0117, 0.0050] | [-0.0112, 0.0055] | [-0.0082, -0.0002] | [-0.0106, 0.0049] |
| B | 5 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | convnext_tiny field+target [nosub, gray, ln=none, area=none] | -0.0025 [-0.0088, 0.0033] | [-0.0086, 0.0030] | [-0.0070, 0.0002] | [-0.0086, 0.0026] |
| B | 5 | mean_class | clipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=none] | -0.0045 [-0.0101, 0.0011] | [-0.0104, 0.0012] | [-0.0115, -0.0000] | [-0.0113, 0.0021] |
| B | 5 | mean_class | unclipped | norm_nosub_minus_v1 | nosub - v1 (comparison - comparison) | resnet18 field+target [nosub, gray, ln=none, area=none] | -0.0021 [-0.0079, 0.0040] | [-0.0084, 0.0039] | [-0.0111, 0.0047] | [-0.0093, 0.0050] |
