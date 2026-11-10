"""指标解析单元测试。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.domain import extract_metrics


class TestMetricExtraction(unittest.TestCase):
    """指标抽取测试（覆盖区间/等级/统计/单值四种形态）。"""

    def test_rain_range(self):
        """降水区间：0.1～23.5 毫米。"""
        metrics = extract_metrics("全省降水量介于0.1～23.5毫米之间")
        rain = [m for m in metrics if m.metric_code == "precipitation_total_range"]
        self.assertTrue(rain)
        self.assertEqual(rain[0].min_value, 0.1)
        self.assertEqual(rain[0].max_value, 23.5)

    def test_wind_gust_value(self):
        """极大风速单值：17 m/s，地点天镇（括号句式）。"""
        metrics = extract_metrics("极大风速达到17 m/s（天镇）")
        wind = [m for m in metrics if m.metric_code == "wind_gust_max_speed"]
        self.assertTrue(wind)
        self.assertEqual(wind[0].value, 17.0)
        self.assertEqual(wind[0].location, "天镇")

    def test_scale(self):
        """极大风速等级：达到 13 级。"""
        metrics = extract_metrics("极大风速达到13级")
        wind = [m for m in metrics if m.metric_code == "wind_gust_max_speed"]
        self.assertTrue(wind)
        self.assertEqual(wind[0].scale, "13 级")

    def test_count_mapping(self):
        """统计形态映射到计数指标：117 个县 0℃ 以下。"""
        metrics = extract_metrics("全省共117个县（市、区）最低气温在0℃以下")
        below = [m for m in metrics if m.metric_code == "temp_below_0_count"]
        self.assertTrue(below)
        self.assertEqual(below[0].stat_count, 117)

    def test_negative_temp(self):
        """负温度保留负号：最低气温 -25.6℃。"""
        metrics = extract_metrics("最低气温介于-25.6℃（新荣）～-2.7℃（永济）之间")
        temp = [m for m in metrics if m.metric_code == "temp_min"]
        self.assertTrue(temp)
        self.assertEqual(temp[0].value, -25.6)
        self.assertEqual(temp[0].location, "新荣")

    def test_no_date_noise(self):
        """日期/时间数字不应被误抽为指标值。"""
        metrics = extract_metrics("1 月 11 日 08 时，最低气温为 -10.5℃")
        temp = [m for m in metrics if m.metric_code == "temp_min"]
        self.assertTrue(temp)
        # 只有 -10.5 一个可信指标值
        self.assertEqual(len(temp), 1)
        self.assertEqual(temp[0].value, -10.5)

    def test_level_wind_count_not_scale(self):
        """“共116县市出现5级以上大风”应抽为阈值计数，而不是风力等级。"""
        metrics = extract_metrics("全省共116县市出现5 级以上大风天气")

        self.assertEqual(len(metrics), 1)
        self.assertEqual(metrics[0].metric_code, "wind_speed_ge_threshold_count")
        self.assertEqual(metrics[0].threshold, 5.0)
        self.assertEqual(metrics[0].stat_count, 116)

    def test_snow_depth_threshold_count(self):
        """“积雪深度≥5cm 有8站”应抽为积雪阈值计数。"""
        metrics = extract_metrics("25日08时观测积雪深度≧5cm 的有8站")

        self.assertEqual(len(metrics), 1)
        self.assertEqual(metrics[0].metric_code, "snow_ge_5_count")
        self.assertEqual(metrics[0].threshold, 5.0)
        self.assertEqual(metrics[0].stat_count, 8)

    def test_precipitable_water_is_not_precipitation(self):
        """“整层可降水量”不是地面降水量，应跳过。"""
        metrics = extract_metrics("山西南部整层可降水量达 15mm以上")
        self.assertEqual(metrics, [])

    def test_average_precipitation_maps_to_avg_metric(self):
        """“平均降水量7.3毫米”应映射到平均降水量。"""
        metrics = extract_metrics("全省平均降水量7.3毫米")

        self.assertEqual(len(metrics), 1)
        self.assertEqual(metrics[0].metric_code, "precipitation_avg")
        self.assertEqual(metrics[0].value, 7.3)

    def test_temperature_drop_count_is_not_below_zero_count(self):
        """“117个县均出现降温”不能误映射为 0℃ 以下县数。"""
        metrics = extract_metrics("全省共117个县（市、区）均出现降温")
        self.assertEqual(metrics, [])

    def test_extract_multiple_gust_level_ranges(self):
        """“极大风6-8级，山区9-10级”应抽出两个等级区间。"""
        metrics = extract_metrics("极大风6-8级，山区9-10级")
        scales = sorted(
            item.scale for item in metrics if item.metric_code == "wind_gust_max_scale"
        )
        self.assertEqual(scales, ["6-8 级", "9-10 级"])

    def test_average_wind_level_is_not_gust_scale(self):
        """“过程平均风力4-7级”不是极大风等级。"""
        self.assertEqual(extract_metrics("过程平均风力4-7级"), [])


if __name__ == "__main__":
    unittest.main()
