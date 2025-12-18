package com.example.signlanguage.ui.profile

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.signlanguage.ui.theme.LocalUIScale
import com.example.signlanguage.ui.viewmodel.AuthViewModel
import kotlinx.coroutines.flow.first

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ProfileScreen(
    onBackClick: () -> Unit = {},
    onNavigateToLogin: () -> Unit = {}
) {
    val scale = LocalUIScale.current
    val authViewModel: AuthViewModel = viewModel()
    val isLoggedIn by authViewModel.isLoggedIn.collectAsState()

    var nickname by remember { mutableStateOf("사용자") }

    LaunchedEffect(isLoggedIn) {
        if (isLoggedIn) {
            authViewModel.getUserNickname().collect { name ->
                nickname = name ?: "사용자"
            }
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Text(
                        text = "프로필",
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
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(paddingValues)
                .background(Color(0xFFF5F5F5))
                .padding(scale.dp(24)),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Spacer(modifier = Modifier.height(scale.dp(32)))

            // 프로필 아이콘
            Box(
                modifier = Modifier
                    .size(scale.dp(140))
                    .background(
                        color = Color(0xFF5C6BC0),
                        shape = CircleShape
                    ),
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = Icons.Default.Person,
                    contentDescription = null,
                    tint = Color.White,
                    modifier = Modifier.size(scale.dp(80))
                )
            }

            Spacer(modifier = Modifier.height(scale.dp(32)))

            if (isLoggedIn) {
                // 로그인 상태
                Text(
                    text = nickname,
                    fontSize = scale.sp(32),
                    fontWeight = FontWeight.Bold,
                    color = Color.Black
                )

                Spacer(modifier = Modifier.height(scale.dp(12)))

                Text(
                    text = "로그인 됨",
                    fontSize = scale.sp(20),
                    color = Color(0xFF66BB6A),
                    fontWeight = FontWeight.Medium
                )
            } else {
                // 비로그인 상태
                Text(
                    text = "로그인이 필요합니다",
                    fontSize = scale.sp(28),
                    fontWeight = FontWeight.Bold,
                    color = Color.Gray
                )

                Spacer(modifier = Modifier.height(scale.dp(24)))

                Button(
                    onClick = onNavigateToLogin,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(scale.dp(60)),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = Color(0xFF5C6BC0)
                    ),
                    shape = RoundedCornerShape(scale.dp(16))
                ) {
                    Text(
                        text = "로그인하기",
                        fontSize = scale.sp(24),
                        fontWeight = FontWeight.Bold
                    )
                }
            }

            Spacer(modifier = Modifier.height(scale.dp(40)))

            // 정보 카드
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
                    InfoItem(
                        icon = Icons.Default.Info,
                        label = "앱 버전",
                        value = "1.0.0",
                        scale = scale
                    )

                    HorizontalDivider(
                        modifier = Modifier.padding(vertical = scale.dp(16))
                    )

                    InfoItem(
                        icon = Icons.Default.Description,
                        label = "개발자",
                        value = "수어 번역 팀",
                        scale = scale
                    )
                }
            }
        }
    }
}

@Composable
private fun InfoItem(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    label: String,
    value: String,
    scale: com.example.signlanguage.ui.theme.ScaledDimensions
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(scale.dp(16))
        ) {
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = Color(0xFF5C6BC0),
                modifier = Modifier.size(scale.dp(32))
            )
            Text(
                text = label,
                fontSize = scale.sp(22),
                fontWeight = FontWeight.Medium,
                color = Color.Black
            )
        }

        Text(
            text = value,
            fontSize = scale.sp(20),
            color = Color.Gray
        )
    }
}