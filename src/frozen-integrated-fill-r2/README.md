# 整合策略的小盒分批盒沿分支

工厂 `frozen_integrated_fill_policy_r2:make_candidate` 在首版整合策略内复用小盒分批刚性盒沿。只有空小盒的变长分批路线满足模板条件，并且现有盒沿跟踪器尚未安装时，才安装小盒跟踪器。预填和大盒路线保留各自的公开条件。小盒独立分支的物理结果见 `checks/frozen-small-fragment-rim-native8-r1-final.json`。
