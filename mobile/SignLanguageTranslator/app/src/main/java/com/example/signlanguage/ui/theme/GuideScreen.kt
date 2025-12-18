package com.example.signlanguage.ui.guide

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.signlanguage.ui.theme.LocalUIScale

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun GuideScreen(
    onBackClick: () -> Unit = {}
) {
    val scale = LocalUIScale.current
    val scrollState = rememberScrollState()

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Text(
                        text = "사용 가이드",
                        fontSize = scale.sp(28),
                        fontWeight = FontWeight.Bold
                    )
                },
                navigationIcon = {
                    IconButton(onClick = onBackClick) {
                        Icon(
                            imageVector = Icons.Default.ArrowBack,
                            contentDescription = "뒤로가기",
                            tint = Color.White,
                            modifier = Modifier.size(scale.dp(32))
                        )
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = Color(0xFF5C6BC0)
                )
            )
        }
    ) { paddingValues ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(paddingValues)
        ) {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color(0xFFF5F5F5))
                    .verticalScroll(scrollState)
                    .padding(scale.dp(24))
                    .padding(bottom = scale.dp(100)), // 버튼 공간 확보
                verticalArrangement = Arrangement.spacedBy(scale.dp(24))
            ) {
                // 앱 소개
                GuideCard(
                    icon = Icons.Default.Info,
                    title = "앱 소개",
                    content = "이 앱은 청각장애인과 비장애인의\n원활한 의사소통을 돕는 수어 번역 앱입니다.",
                    scale = scale
                )

                // 수어 → 텍스트
                GuideCard(
                    icon = Icons.Default.Videocam,
                    title = "수어를 텍스트로 번역",
                    content = "1. 화면을 '수어 → 텍스트' 모드로 설정하세요\n\n2. 카메라를 정면으로 향하게 하세요\n\n3. 녹화 버튼(▶)을 눌러 수어를 촬영하세요\n\n4. 정지 버튼(■)을 누르면 자동으로 번역됩니다\n\n5. 번역된 텍스트가 아래 화면에 표시됩니다",
                    scale = scale
                )

                // 텍스트 → 수어
                GuideCard(
                    icon = Icons.Default.Translate,
                    title = "텍스트를 수어로 번역",
                    content = "1. 화면을 '텍스트 → 수어' 모드로 설정하세요\n\n2. 아래 입력창에 텍스트를 입력하세요\n\n3. 번역 버튼을 누르세요\n\n4. 수어 영상이 큰 화면으로 표시됩니다\n\n5. 영상을 보며 수어를 배울 수 있습니다",
                    scale = scale
                )

                // 팁
                GuideCard(
                    icon = Icons.Default.Lightbulb,
                    title = "사용 팁",
                    content = "• 조명이 밝은 곳에서 촬영하세요\n\n• 카메라에 얼굴과 손이 모두 보이게 하세요\n\n• 천천히 정확하게 수어를 표현하세요\n\n• 잘 안 될 때는 다시 한번 시도하세요",
                    scale = scale
                )

                // 문의
                GuideCard(
                    icon = Icons.Default.Email,
                    title = "문의하기",
                    content = "궁금한 점이 있으시면\n이메일로 문의해주세요\n\nsignlanguage@example.com",
                    scale = scale
                )

                Spacer(modifier = Modifier.height(scale.dp(20)))
            }

            // 하단 고정 확인 버튼
            Button(
                onClick = onBackClick,
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
                    .padding(scale.dp(24))
                    .height(scale.dp(70)),
                colors = ButtonDefaults.buttonColors(
                    containerColor = Color(0xFF5C6BC0)
                ),
                shape = RoundedCornerShape(scale.dp(16)),
                elevation = ButtonDefaults.buttonElevation(
                    defaultElevation = scale.dp(8)
                )
            ) {
                Row(
                    horizontalArrangement = Arrangement.Center,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(
                        imageVector = Icons.Default.CheckCircle,
                        contentDescription = "확인",
                        modifier = Modifier.size(scale.dp(32)),
                        tint = Color.White
                    )
                    Spacer(modifier = Modifier.width(scale.dp(12)))
                    Text(
                        text = "확인",
                        fontSize = scale.sp(26),
                        fontWeight = FontWeight.Bold
                    )
                }
            }
        }
    }
}

@Composable
private fun GuideCard(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    title: String,
    content: String,
    scale: com.example.signlanguage.ui.theme.ScaledDimensions
) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(
            containerColor = Color.White
        ),
        shape = RoundedCornerShape(scale.dp(16))
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(scale.dp(24))
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(scale.dp(16))
            ) {
                Icon(
                    imageVector = icon,
                    contentDescription = null,
                    tint = Color(0xFF5C6BC0),
                    modifier = Modifier.size(scale.dp(36))
                )
                Text(
                    text = title,
                    fontSize = scale.sp(26),
                    fontWeight = FontWeight.Bold,
                    color = Color.Black
                )
            }

            Spacer(modifier = Modifier.height(scale.dp(16)))

            Text(
                text = content,
                fontSize = scale.sp(20),
                color = Color.Black,
                lineHeight = scale.sp(30)
            )
        }
    }
}