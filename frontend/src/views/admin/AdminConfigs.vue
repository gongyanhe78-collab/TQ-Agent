<template>
  <div class="admin-page">
    <!-- 顶部操作栏：新增配置 + 已知键提示 -->
    <el-card class="mb16">
      <div class="filter-bar">
        <el-button type="primary" @click="openCreate">+ 新增灰度配置</el-button>
        <span class="total-hint">共 {{ items.length }} 条动态配置</span>
        <span class="known-hint">已知键：{{ knownKeys.join(" / ") }}</span>
      </div>
    </el-card>

    <!-- 配置列表 -->
    <el-card>
      <el-table v-loading="loading" :data="items" stripe>
        <el-table-column prop="key" label="配置键" min-width="200" show-overflow-tooltip />
        <el-table-column label="启用" width="90">
          <template #default="{ row }">
            <el-tag :type="row.rule && row.rule.enabled === false ? 'info' : 'success'" size="small">
              {{ row.rule && row.rule.enabled === false ? "停用" : "启用" }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column label="兜底默认值" min-width="150" show-overflow-tooltip>
          <template #default="{ row }">
            <span v-if="row.rule && row.rule.default_value != null">{{ row.rule.default_value }}</span>
            <span v-else class="muted">未设（走静态默认）</span>
          </template>
        </el-table-column>
        <el-table-column label="当前解析值" min-width="150" show-overflow-tooltip>
          <template #default="{ row }">
            <span>{{ row.resolved ? row.resolved.value : "—" }}</span>
          </template>
        </el-table-column>
        <el-table-column label="来源" width="90">
          <template #default="{ row }">
            <el-tag :type="row.resolved && row.resolved.source === 'dynamic' ? 'warning' : 'info'" size="small">
              {{ row.resolved && row.resolved.source === "dynamic" ? "动态" : "静态" }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column label="变体数" width="80">
          <template #default="{ row }">{{ (row.rule && row.rule.variants) ? row.rule.variants.length : 0 }}</template>
        </el-table-column>
        <el-table-column label="版本" width="80">
          <template #default="{ row }">v{{ row.version || 0 }}</template>
        </el-table-column>
        <el-table-column prop="updated_at" label="更新时间" width="190" />
        <el-table-column label="操作" min-width="150" fixed="right">
          <template #default="{ row }">
            <el-button size="small" @click="openEdit(row)">编辑</el-button>
            <el-button size="small" type="danger" plain @click="handleDelete(row)">删除</el-button>
          </template>
        </el-table-column>
      </el-table>
      <el-empty v-if="!loading && items.length === 0" description="暂无动态配置，灰度未启用（沿用静态默认值）" />
    </el-card>

    <!-- 新增 / 编辑弹窗 -->
    <el-dialog v-model="dialog.visible" :title="dialog.isEdit ? '编辑灰度配置' : '新增灰度配置'" width="780px">
      <el-form label-position="top">
        <el-form-item label="配置键（key）">
          <el-select
            v-model="dialog.form.key"
            :disabled="dialog.isEdit"
            filterable
            allow-create
            default-first-option
            placeholder="选择或输入配置键"
            style="width: 100%"
          >
            <el-option v-for="k in knownKeys" :key="k" :label="k" :value="k" />
          </el-select>
        </el-form-item>

        <el-form-item label="兜底默认值（default_value，已知键可留空走静态默认）">
          <el-input v-model="dialog.form.defaultValue" placeholder="如 qwen-plus（留空则用静态默认）" />
        </el-form-item>

        <el-form-item label="启用该灰度">
          <el-switch v-model="dialog.form.enabled" active-text="启用" inactive-text="停用" />
        </el-form-item>

        <el-divider content-position="left">变体（variants）</el-divider>
        <div v-for="(v, idx) in dialog.form.variants" :key="idx" class="variant-row">
          <el-input v-model="v.value" placeholder="变体值（如 qwen3.8-flash）" class="v-value" />
          <el-input-number v-model="v.weight" :min="0" :max="1" :step="0.1" :precision="2" class="v-weight" controls-position="right" />
          <el-input v-model="v.userGroupText" placeholder="user_group（逗号分隔用户id）" class="v-user" />
          <el-input v-model="v.conditionsText" placeholder="conditions（JSON，可选）" class="v-cond" />
          <el-button type="danger" text @click="removeVariant(idx)">删除</el-button>
        </div>
        <el-button size="small" type="primary" plain @click="addVariant">+ 添加变体</el-button>
        <div v-if="weightSumError" class="form-error">{{ weightSumError }}</div>
        <div v-if="dialog.form.variants.length" class="muted">
          权重总和：{{ weightSum.toFixed(2) }}（weight=1.0 即全量切新，0 表示该变体不参与分桶）
        </div>
      </el-form>
      <template #footer>
        <el-button @click="dialog.visible = false">取消</el-button>
        <el-button type="primary" :loading="dialog.submitting" @click="handleSubmit">保存</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup>
import { computed, onMounted, ref } from "vue";
import { ElMessage, ElMessageBox } from "element-plus";
import { deleteAdminConfig, fetchAdminConfigs, upsertAdminConfig } from "../../api";

// 已知可被动态覆盖的模型键（与后端 STATIC_DEFAULTS 对齐）。
const knownKeys = [
  "dashscope_chat_model",
  "dashscope_supervisor_model",
  "dashscope_embedding_model",
  "dashscope_rerank_model",
];

const items = ref([]);
const loading = ref(false);

const emptyForm = () => ({
  key: "",
  defaultValue: "",
  enabled: true,
  variants: [],
});

const dialog = ref({ visible: false, isEdit: false, submitting: false, form: emptyForm() });

const addVariant = () => {
  dialog.value.form.variants.push({ value: "", weight: 0, userGroupText: "", conditionsText: "" });
};

const removeVariant = (idx) => {
  dialog.value.form.variants.splice(idx, 1);
};

const weightSum = computed(() =>
  dialog.value.form.variants.reduce((sum, v) => sum + (Number(v.weight) || 0), 0)
);

const weightSumError = computed(() => (weightSum.value > 1 ? "变体权重之和不能超过 1" : ""));

const load = async () => {
  loading.value = true;
  try {
    const data = await fetchAdminConfigs();
    items.value = data.items || [];
  } catch (error) {
    ElMessage.error(error?.message || "灰度配置加载失败");
  } finally {
    loading.value = false;
  }
};

const openCreate = () => {
  dialog.value = { visible: true, isEdit: false, submitting: false, form: emptyForm() };
};

const openEdit = (row) => {
  const rule = row.rule || {};
  const variants = (rule.variants || []).map((v) => ({
    value: String(v.value ?? ""),
    weight: Number(v.weight) || 0,
    userGroupText: Array.isArray(v.user_group)
      ? v.user_group.join(", ")
      : v.user_group
        ? String(v.user_group)
        : "",
    conditionsText: v.conditions ? JSON.stringify(v.conditions) : "",
  }));
  dialog.value = {
    visible: true,
    isEdit: true,
    submitting: false,
    form: {
      key: row.key,
      defaultValue: rule.default_value != null ? String(rule.default_value) : "",
      enabled: rule.enabled !== false,
      variants,
    },
  };
};

// 把表单组装为后端规则 {default_value, variants, enabled}；conditions JSON 非法时抛错。
const buildRule = () => {
  const form = dialog.value.form;
  const variants = form.variants
    .filter((v) => String(v.value).trim() !== "")
    .map((v) => {
      const variant = { value: String(v.value).trim(), weight: Number(v.weight) || 0 };
      const ug = String(v.userGroupText || "")
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      if (ug.length) variant.user_group = ug;
      const condText = String(v.conditionsText || "").trim();
      if (condText) {
        try {
          variant.conditions = JSON.parse(condText);
        } catch {
          throw new Error(`变体「${variant.value}」的 conditions 不是合法 JSON`);
        }
      }
      return variant;
    });
  const rule = { variants, enabled: form.enabled };
  const dv = String(form.defaultValue || "").trim();
  if (dv) rule.default_value = dv;
  return rule;
};

const handleSubmit = async () => {
  const form = dialog.value.form;
  if (!String(form.key).trim()) {
    ElMessage.warning("请填写配置键");
    return;
  }
  if (weightSum.value > 1) {
    ElMessage.warning("变体权重之和不能超过 1");
    return;
  }
  // 非已知键（自定义键）必须提供 default_value。
  if (!knownKeys.includes(form.key) && !String(form.defaultValue).trim()) {
    ElMessage.warning("自定义键必须填写兜底默认值（default_value）");
    return;
  }
  let rule;
  try {
    rule = buildRule();
  } catch (error) {
    ElMessage.error(error?.message || "规则构建失败");
    return;
  }
  dialog.value.submitting = true;
  try {
    await upsertAdminConfig(form.key.trim(), rule);
    ElMessage.success("配置已保存");
    dialog.value.visible = false;
    await load();
  } catch (error) {
    ElMessage.error(error?.message || "保存失败");
  } finally {
    dialog.value.submitting = false;
  }
};

const handleDelete = async (row) => {
  try {
    await ElMessageBox.confirm(
      `确认删除配置「${row.key}」？删除后将回退到静态默认值。`,
      "删除灰度配置",
      { type: "warning", confirmButtonText: "确认删除", cancelButtonText: "取消" }
    );
  } catch {
    return;
  }
  try {
    await deleteAdminConfig(row.key);
    ElMessage.success("已删除，回退到静态默认");
    await load();
  } catch (error) {
    ElMessage.error(error?.message || "删除失败");
  }
};

onMounted(load);
</script>

<style scoped>
.admin-page {
  max-width: 1200px;
}

.mb16 {
  margin-bottom: 16px;
}

.filter-bar {
  align-items: center;
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.total-hint {
  color: #909399;
  font-size: 13px;
}

.known-hint {
  color: #909399;
  font-size: 13px;
}

.muted {
  color: #c0c4cc;
  font-size: 12px;
}

.form-error {
  color: #f56c6c;
  font-size: 13px;
  margin-top: 6px;
}

.variant-row {
  align-items: center;
  display: flex;
  gap: 8px;
  margin-bottom: 8px;
}

.variant-row .v-value {
  width: 200px;
}

.variant-row .v-weight {
  width: 120px;
}

.variant-row .v-user {
  width: 200px;
}

.variant-row .v-cond {
  width: 200px;
}
</style>
