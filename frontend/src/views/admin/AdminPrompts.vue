<template>
  <div class="admin-page prompts-page">
    <div class="prompt-layout">
      <!-- 左侧：模板列表 -->
      <el-card class="prompt-list-card">
        <template #header>模板列表</template>
        <div v-loading="listLoading" class="prompt-list">
          <div
            v-for="item in promptList"
            :key="item.name"
            class="prompt-item"
            :class="{ active: item.name === selectedName }"
            @click="selectPrompt(item.name)"
          >
            <div class="prompt-name">{{ item.name }}</div>
            <div class="prompt-meta">
              共 {{ item.version_count }} 版 · 启用 v{{ item.enabled_version || 0 }}
              <span v-if="item.ab_split != null"> · A/B {{ Math.round(item.ab_split * 100) }}%</span>
            </div>
          </div>
          <el-empty v-if="!listLoading && promptList.length === 0" description="暂无模板" />
        </div>
      </el-card>

      <!-- 右侧：版本列表 -->
      <el-card class="prompt-detail-card">
        <template #header>
          <div class="detail-head">
            <span class="detail-title">{{ selectedName || "未选择模板" }}</span>
            <el-button size="small" type="primary" :disabled="!selectedName" @click="openPublish">
              发布新版本
            </el-button>
          </div>
        </template>
        <el-table v-loading="versionLoading" :data="versions" stripe>
          <el-table-column prop="version" label="版本" width="70" />
          <el-table-column label="状态" width="90">
            <template #default="{ row }">
              <el-tag v-if="row.enabled" type="success" size="small">启用</el-tag>
              <el-tag v-else type="info" size="small">历史</el-tag>
            </template>
          </el-table-column>
          <el-table-column label="A/B 比例" width="100">
            <template #default="{ row }">
              <span>{{ row.ab_split == null ? "—" : `${Math.round(row.ab_split * 100)}%` }}</span>
            </template>
          </el-table-column>
          <el-table-column prop="created_by" label="创建人" min-width="120" show-overflow-tooltip />
          <el-table-column prop="created_at" label="创建时间" width="180" />
          <el-table-column label="操作" min-width="230" fixed="right">
            <template #default="{ row }">
              <el-button size="small" @click="viewContent(row)">内容</el-button>
              <el-button size="small" :disabled="!row.enabled" @click="openAb(row)">设 A/B</el-button>
              <el-button
                size="small"
                type="warning"
                plain
                :disabled="row.enabled"
                @click="handleRollback(row)"
              >
                回滚
              </el-button>
            </template>
          </el-table-column>
        </el-table>
        <el-empty v-if="!versionLoading && versions.length === 0" description="选择左侧模板查看版本" />
      </el-card>
    </div>

    <!-- 版本内容查看弹窗 -->
    <el-dialog v-model="contentDialog.visible" :title="contentDialog.title" width="720px">
      <div class="content-block">
        <div class="sub-title">content（点击复制）</div>
        <pre class="pre-block" @click="copyContent">{{ contentDialog.content }}</pre>
        <div class="sub-title">params（JSON）</div>
        <pre class="pre-block">{{ contentDialog.paramsText }}</pre>
      </div>
      <template #footer>
        <el-button @click="copyContent">复制内容</el-button>
        <el-button type="primary" @click="contentDialog.visible = false">关闭</el-button>
      </template>
    </el-dialog>

    <!-- 发布新版本弹窗 -->
    <el-dialog v-model="publishDialog.visible" :title="`发布新版本：${selectedName || ''}`" width="720px">
      <el-form label-position="top">
        <el-form-item label="content（Prompt 内容）">
          <el-input
            v-model="publishDialog.content"
            type="textarea"
            :rows="12"
            placeholder="输入 Prompt 模板内容"
          />
        </el-form-item>
        <el-form-item label="params（JSON，可选）">
          <el-input
            v-model="publishDialog.paramsText"
            type="textarea"
            :rows="4"
            placeholder='如 {"model": "qwen-plus"}，留空表示 {}'
          />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="publishDialog.visible = false">取消</el-button>
        <el-button type="primary" :loading="publishDialog.submitting" @click="handlePublish">发布</el-button>
      </template>
    </el-dialog>

    <!-- 设置 A/B 比例弹窗 -->
    <el-dialog v-model="abDialog.visible" :title="`设置 A/B 比例：${selectedName || ''}`" width="420px">
      <el-form label-position="top">
        <el-form-item label="B 版流量比例（0 ~ 1，留空清除 A/B）">
          <el-input-number
            v-model="abDialog.abSplit"
            :min="0"
            :max="1"
            :step="0.1"
            :precision="2"
            style="width: 200px"
          />
          <el-checkbox v-model="abDialog.clearAb" class="clear-ab">清除 A/B</el-checkbox>
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="abDialog.visible = false">取消</el-button>
        <el-button type="primary" :loading="abDialog.submitting" @click="handleAb">保存</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup>
import { onMounted, ref } from "vue";
import { ElMessage, ElMessageBox } from "element-plus";
import {
  fetchAdminPrompts,
  fetchAdminPromptVersions,
  publishAdminPrompt,
  rollbackAdminPrompt,
  setAdminPromptAb,
} from "../../api";

// 模板列表与选中项。
const promptList = ref([]);
const listLoading = ref(false);
const selectedName = ref("");
const versions = ref([]);
const versionLoading = ref(false);

// 内容查看弹窗状态。
const contentDialog = ref({
  visible: false,
  title: "",
  content: "",
  paramsText: "{}",
});

// 发布弹窗状态。
const publishDialog = ref({
  visible: false,
  content: "",
  paramsText: "{}",
  submitting: false,
});

// A/B 弹窗状态。
const abDialog = ref({
  visible: false,
  abSplit: 0.5,
  clearAb: false,
  submitting: false,
});

// 加载模板列表。
const loadList = async () => {
  listLoading.value = true;
  try {
    const data = await fetchAdminPrompts();
    promptList.value = data.items || [];
    if (promptList.value.length > 0) {
      selectedName.value = promptList.value[0].name;
      await loadVersions(selectedName.value);
    }
  } catch (error) {
    ElMessage.error(error?.message || "模板列表加载失败");
  } finally {
    listLoading.value = false;
  }
};

// 加载选中模板的全部版本。
const loadVersions = async (name) => {
  versionLoading.value = true;
  versions.value = [];
  try {
    const data = await fetchAdminPromptVersions(name);
    versions.value = data.versions || [];
  } catch (error) {
    ElMessage.error(error?.message || "版本列表加载失败");
  } finally {
    versionLoading.value = false;
  }
};

// 切换选中模板。
const selectPrompt = async (name) => {
  selectedName.value = name;
  await loadVersions(name);
};

// 打开内容查看弹窗。
const viewContent = (row) => {
  contentDialog.value = {
    visible: true,
    title: `${selectedName.value} v${row.version}`,
    content: row.content,
    paramsText: JSON.stringify(row.params || {}, null, 2),
  };
};

// 复制 Prompt 内容到剪贴板。
const copyContent = async () => {
  try {
    await navigator.clipboard.writeText(contentDialog.value.content);
    ElMessage.success("已复制 Prompt 内容");
  } catch {
    ElMessage.error("复制失败，请手动选择复制");
  }
};

// 打开发布弹窗。
const openPublish = () => {
  publishDialog.value = { visible: true, content: "", paramsText: "{}", submitting: false };
};

// 校验 params JSON 并发布新版本。
const handlePublish = async () => {
  if (!selectedName.value) return;
  let params = {};
  const raw = publishDialog.value.paramsText.trim();
  if (raw) {
    try {
      params = JSON.parse(raw);
    } catch {
      ElMessage.error("params 不是合法的 JSON");
      return;
    }
  }
  if (!publishDialog.value.content.trim()) {
    ElMessage.warning("Prompt 内容不能为空");
    return;
  }
  publishDialog.value.submitting = true;
  try {
    await publishAdminPrompt(selectedName.value, publishDialog.value.content, params);
    ElMessage.success("新版本已发布并启用");
    publishDialog.value.visible = false;
    await loadVersions(selectedName.value);
    await loadList();
  } catch (error) {
    ElMessage.error(error?.message || "发布失败");
  } finally {
    publishDialog.value.submitting = false;
  }
};

// 回滚到指定版本：二次确认。
const handleRollback = async (row) => {
  try {
    await ElMessageBox.confirm(
      `确认回滚到 v${row.version}？该版本将变为启用版本。`,
      "回滚 Prompt",
      { type: "warning", confirmButtonText: "确认回滚", cancelButtonText: "取消" }
    );
  } catch {
    return;
  }
  try {
    await rollbackAdminPrompt(selectedName.value, row.version);
    ElMessage.success("已回滚");
    await loadVersions(selectedName.value);
    await loadList();
  } catch (error) {
    ElMessage.error(error?.message || "回滚失败");
  }
};

// 打开 A/B 设置弹窗（取当前启用版本的 ab_split 作为初始值）。
const openAb = (row) => {
  abDialog.value = {
    visible: true,
    abSplit: row.ab_split ?? 0.5,
    clearAb: row.ab_split == null,
    submitting: false,
  };
};

// 保存 A/B 比例（clearAb 时传 null 表示清除）。
const handleAb = async () => {
  if (!selectedName.value) return;
  const abSplit = abDialog.value.clearAb ? null : Number(abDialog.value.abSplit);
  if (abSplit !== null && (Number.isNaN(abSplit) || abSplit < 0 || abSplit > 1)) {
    ElMessage.warning("A/B 比例需在 0 ~ 1 之间");
    return;
  }
  abDialog.value.submitting = true;
  try {
    await setAdminPromptAb(selectedName.value, abSplit);
    ElMessage.success(abSplit === null ? "已清除 A/B 分配" : `A/B 比例已设为 ${Math.round(abSplit * 100)}%`);
    abDialog.value.visible = false;
    await loadVersions(selectedName.value);
    await loadList();
  } catch (error) {
    ElMessage.error(error?.message || "A/B 设置失败");
  } finally {
    abDialog.value.submitting = false;
  }
};

onMounted(loadList);
</script>

<style scoped>
.admin-page {
  max-width: 1400px;
}

.prompt-layout {
  display: grid;
  gap: 16px;
  grid-template-columns: 300px 1fr;
}

@media (max-width: 900px) {
  .prompt-layout {
    grid-template-columns: 1fr;
  }
}

.prompt-list-card,
.prompt-detail-card {
  min-height: 420px;
}

.prompt-list {
  max-height: 520px;
  overflow-y: auto;
}

.prompt-item {
  border: 1px solid #e4e7ed;
  border-radius: 6px;
  cursor: pointer;
  margin-bottom: 8px;
  padding: 10px 12px;
  transition: border-color 0.2s, background 0.2s;
}

.prompt-item:hover {
  border-color: #409eff;
}

.prompt-item.active {
  background: #ecf5ff;
  border-color: #409eff;
}

.prompt-name {
  color: #303133;
  font-size: 14px;
  font-weight: 600;
  word-break: break-all;
}

.prompt-meta {
  color: #909399;
  font-size: 12px;
  margin-top: 4px;
}

.detail-head {
  align-items: center;
  display: flex;
  justify-content: space-between;
}

.detail-title {
  font-weight: 600;
}

.content-block .sub-title {
  color: #606266;
  font-size: 13px;
  margin: 10px 0 6px;
}

.pre-block {
  background: #f7f8fa;
  border: 1px solid #e4e7ed;
  border-radius: 6px;
  cursor: copy;
  font-family: Consolas, Monaco, monospace;
  font-size: 12px;
  line-height: 1.6;
  margin: 0;
  max-height: 320px;
  overflow: auto;
  padding: 12px;
  white-space: pre-wrap;
  word-break: break-all;
}

.clear-ab {
  margin-left: 12px;
}
</style>