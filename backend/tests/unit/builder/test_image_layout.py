"""图片版面分组与图注映射测试。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.builder.image_layout import (
    CaseStart,
    CaptionLine,
    ImageBox,
    case_index_for_position,
    caption_to_disasters,
    caption_to_image_type,
    group_page_figures,
)


class TestFigureGrouping(unittest.TestCase):
    """图注应绑定其上方的一组图片。"""

    def test_groups_two_side_by_side_images(self):
        """并排两张图应合成一个图组。"""
        figures = group_page_figures(
            images=[
                ImageBox(10, 10, 40, 30),
                ImageBox(50, 10, 80, 30),
            ],
            captions=[CaptionLine(40, "图1 降水量分布")],
        )

        self.assertEqual(len(figures), 1)
        self.assertEqual(figures[0].caption, "图1 降水量分布")
        self.assertEqual(figures[0].box, (10, 10, 80, 30))

    def test_groups_two_caption_sections(self):
        """同一页两个图注应分别绑定各自的图片组。"""
        figures = group_page_figures(
            images=[
                ImageBox(10, 10, 40, 30),
                ImageBox(10, 100, 40, 130),
            ],
            captions=[
                CaptionLine(50, "图1 第一组"),
                CaptionLine(150, "图2 第二组"),
            ],
        )

        self.assertEqual([f.caption for f in figures], ["图1 第一组", "图2 第二组"])
        self.assertEqual(figures[0].box, (10, 10, 40, 30))
        self.assertEqual(figures[1].box, (10, 100, 40, 130))

    def test_caption_without_images_is_skipped(self):
        """没有对应图片的图注不生成图组。"""
        self.assertEqual(
            group_page_figures([], [CaptionLine(50, "图1 无图片")]),
            [],
        )


class TestCaptionMapping(unittest.TestCase):
    """图注应映射到图片类型与灾种。"""

    def test_image_type_keywords(self):
        """图注关键词应映射到图片类型。"""
        self.assertEqual(caption_to_image_type("图1 累计降水量分布"), "precipitation")
        self.assertEqual(caption_to_image_type("图2 极大风速实况"), "wind")
        self.assertEqual(caption_to_image_type("图3 雷达拼图"), "radar")
        self.assertEqual(caption_to_image_type("图4 卫星云图"), "satellite")
        self.assertEqual(caption_to_image_type("图5 500hPa环流形势"), "synoptic")
        self.assertEqual(caption_to_image_type("图6 850hPa水汽通量散度"), "synoptic")
        self.assertEqual(caption_to_image_type("图7 风廓线图"), "wind")
        self.assertEqual(
            caption_to_image_type("图8 500hPa形势场，阴影为大风区"),
            "synoptic",
        )
        self.assertEqual(caption_to_image_type("图9 850hPa风场及温度场"), "wind")

    def test_caption_disasters_follow_case_members(self):
        """图注灾种不能超出该个例已有的灾种集合。"""
        case_disasters = {"降雪", "大风", "寒潮"}
        self.assertEqual(caption_to_disasters("图1 降水量分布", case_disasters), ["降雪"])
        self.assertEqual(caption_to_disasters("图2 极大风速实况", case_disasters), ["大风"])
        self.assertCountEqual(
            caption_to_disasters("图3 环流形势", case_disasters),
            ["降雪", "大风", "寒潮"],
        )
        self.assertEqual(
            caption_to_disasters("图3 环流形势", case_disasters, "寒潮"),
            ["寒潮"],
        )


class TestCasePosition(unittest.TestCase):
    """图片应按个例标题在页面上的纵坐标归属。"""

    def test_figure_above_title_is_not_assigned_to_case(self):
        """页面上方图件早于个例标题时，应归为月度总结。"""
        starts = [CaseStart(page_no=2, top=330, case_index=0)]
        self.assertIsNone(case_index_for_position(starts, 2, 260))
        self.assertEqual(case_index_for_position(starts, 2, 400), 0)
        self.assertEqual(case_index_for_position(starts, 3, 100), 0)


if __name__ == "__main__":
    unittest.main()
