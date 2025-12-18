package sign2travel.sign2travel_backend.config;

import org.springframework.context.annotation.Configuration;
import org.springframework.web.servlet.config.annotation.CorsRegistry;
import org.springframework.web.servlet.config.annotation.ResourceHandlerRegistry;
import org.springframework.web.servlet.config.annotation.WebMvcConfigurer;

@Configuration
public class WebConfig implements WebMvcConfigurer {

    @Override
    public void addResourceHandlers(ResourceHandlerRegistry registry) {
        registry.addResourceHandler("/videos/**")
                .addResourceLocations("file:/home/t25331/v0.5src/videos/");
    }

    @Override
    public void addCorsMappings(CorsRegistry registry) {
        // ✅ /api + /videos 모두 포함되게 전체 오픈(테스트 단계용)
        registry.addMapping("/**")
                // ✅ 포트까지 대응
                .allowedOriginPatterns(
                        "http://localhost:*",
                        "http://127.0.0.1:*",
                        "http://ceprj2.gachon.ac.kr:*",
                        "https://ceprj2.gachon.ac.kr:*"
                )
                .allowedMethods("GET", "POST", "PUT", "DELETE", "OPTIONS")
                .allowedHeaders("*")
                .allowCredentials(true)
                .maxAge(3600);
    }
}
