from .iq_advisor import advisor_html
from .iq_metrics import metrics_html
"""Offline beginner-friendly report; no extra dependencies."""
from html import escape
from .iq_adaptive import adaptive_html
from datetime import datetime

ACTIONS = {
 'SET_BASELINE':'Установите исходную точку наблюдения',
 'COLLECT':'Продолжайте обычную обработку чеков',
 'CHECK_DATA':'Проверьте файлы обучающих данных',
 'CHECK_AND_TRAIN':'Проверьте данные и рассмотрите экспериментальное обучение',
 'KEEP_ACTIVE':'Оставьте действующую модель',
 'REVIEW_CANDIDATE':'Проверьте новую модель перед принятием',
}

def progress(data, previous, min_new, min_hard):
    new = None if previous is None else {k:v for k,v in data['samples'].items() if k not in previous}
    return {'new':None if new is None else len(new), 'hard':None if new is None else sum(v=='HARD' for v in new.values()), 'min_new':min_new,'min_hard':min_hard,'confirmed_cnn_errors':None}

def health_html(h):
    e=lambda x:escape(str(x))
    c=h['counts']; n=c.get('attempts',0); rate=h['rate']
    status={'NORMAL':'Работает в пределах заданных порогов','ATTENTION':'Требует внимания','INSUFFICIENT':'Недостаточно данных для оценки стабильности'}[h['status']]
    color={'NORMAL':'#15803d','ATTENTION':'#b45309','INSUFFICIENT':'#52606d'}[h['status']]
    tech='Есть зарегистрированные технические ошибки' if c.get('technical_error') else ('Есть подтверждение работы маршрута' if c.get('supported') else 'Пока нет подтверждения успешной работы маршрута')
    rate_text='Нет данных' if rate is None else f'{rate:.1%} ({c.get("supported",0)} из {n})'
    bar='' if rate is None else f'<progress value="{rate}" max="1"></progress>'
    ms=h['median_route_ms']; timing='Нет данных' if ms is None else f'{ms:.1f} мс (замеров: {h["timing_count"]})'
    labels={'attempts':'Наблюдаемые попытки','supported':'Сетка поддержана геометрией','fallback':'Переход на резервный маршрут','partial':'Только видимая часть сетки','technical_error':'Техническая ошибка маршрута','invalid_bounds':'Некорректный выход CNN','unknown_state':'Неизвестное состояние','cache':'Повторы из кеша (исключены)','not_observed':'Нет признака запуска CNN','unobserved_errors':'Задания с error.json без receipt.json','read_errors':'Ошибки чтения'}
    rows=''.join(f'<tr><td>{label}</td><td>{c.get(key,0)}</td></tr>' for key,label in labels.items())
    issues=''.join(f'<tr><td>{e(i["job"])}</td><td>{e(i["kind"])}</td><td>{e(i["reason"])}</td></tr>' for i in h['issues'][:50])
    detail=f'<details><summary>Проблемные задания (до 50 из {len(h["issues"])})</summary><table>{issues}</table></details>' if issues else ''
    return f'<section><h2>Состояние CNN</h2><h3 style="color:{color}">{status}</h3><p>{tech}</p><p><b>Успешность маршрута CNN: {rate_text}</b></p>{bar}<p>Медианное время маршрута: <b>{timing}</b>. Включает геометрию, не чистое время CNN.</p><p>Наблюдений: {n} / {h["min_observations"]}</p><progress value="{min(n,h["min_observations"])}" max="{h["min_observations"]}"></progress><p>Предварительный порог успешности: {h["min_success"]:.0%}. Это не точность CNN и не доказательство стабильности во времени.</p><table>{rows}</table>{detail}<p>Ошибки OCR не считаются ошибками CNN. История может содержать разные версии модели; задания без сохранённой диагностики не входят в процент.</p></section>'


def render(r):
    e=lambda x:escape(str(x))
    d=r['data']; p=r['progress']; c=d['counts']; code=r['decision']
    def bar(label,n,target):
        if n is None: return f'<p>{e(label)}: неизвестно — нет исходной точки.</p>'
        return f'<p><b>{e(label)}: {n} / {target}</b><br><progress value="{min(n,target)}" max="{target}"></progress><br>До порога: {max(0,target-n)}</p>'
    next_steps={
      'SET_BASELINE':'Если список предыдущего обучения неизвестен, сохраните копию текущего iq_report.json под именем iq_baseline.json в той же папке. Это начало наблюдения, а не история обучения.',
      'COLLECT':'Ничего не обучайте сейчас. Обрабатывайте чеки как обычно и повторите запуск контроллера после появления новых данных.',
      'CHECK_DATA':'Перед обучением устраните перечисленные ниже ошибки файлов и повторите запуск.',
      'CHECK_AND_TRAIN':'Проверьте разметку штатным collector.verified. Обучайте только экспериментальную модель. Сравните её с действующей на независимых фотографиях.',
      'KEEP_ACTIVE':'Не заменяйте рабочую модель. Изучите результаты сравнения.',
      'REVIEW_CANDIDATE':'Проверьте независимость теста и полный процесс построения сетки. Решение о замене принимайте вручную.'}
    if r['health']['status']=='ATTENTION':
        next_steps[code] += ' Дополнительно изучите проблемные задания в разделе состояния CNN.'
    comparison=r.get('comparison'); comp='<p>Не проводилось. Реальная точность CNN пока неизвестна.</p>'
    if comparison is not None:
        comp='<table>'+''.join(f'<tr><td>{e(label)}</td><td>{e(comparison[key])}</td></tr>' for label,key in [('Тестовых фотографий','n'),('Исправлено ошибок','improved'),('Новых ошибок','regressed'),('Старая CNN, медиана мс','active_ms'),('Новая CNN, медиана мс','candidate_ms')])+'</table><p>Измеряется только ONNX inference, не весь процесс обработки.</p>'
    rows=''.join(f'<tr><td>{e(label)}</td><td>{c.get(key,0)}</td><td>{e(desc)}</td></tr>' for key,label,desc in [('SILVER','SILVER','Кандидаты обычного качества, не ручная проверка'),('HARD','HARD','Сложный или альтернативный маршрут; не доказанная ошибка CNN'),('REJECTED','REJECTED','Отклонённые примеры'),('PENDING','PENDING','Нет результата отбора'),('EDITED','EDITED','Чеки с ручными правками, исключены'),('DUPLICATE_ACCEPTED','Повторные кандидаты','Не учитываются повторно')])
    errors=''.join(f'<li>{e(x)}</li>' for x in d['errors']) or '<li>Ошибок чтения не обнаружено.</li>'
    details=lambda obj: ''.join(f'<li>{e(k)}: {e(v)}</li>' for k,v in obj.items()) or '<li>Нет данных</li>'
    return f'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>CNN IQ Controller V6</title><style>body{{font:16px/1.55 system-ui,sans-serif;background:#f4f6f8;color:#202a35;max-width:920px;margin:30px auto;padding:0 16px}}section{{background:white;padding:20px;margin:16px 0;border:1px solid #dce2e8;border-radius:10px}}h1,h2{{line-height:1.2}}h2{{font-size:20px}}progress{{width:100%;height:20px;accent-color:#24639b}}table{{border-collapse:collapse;width:100%}}td,th{{padding:9px;border-bottom:1px solid #ddd;text-align:left}}small{{color:#52606d}}code{{overflow-wrap:anywhere}}</style><h1>CNN IQ Controller V6</h1><small>Отчёт: {e(datetime.now().isoformat(timespec='seconds'))} · Не изменяет рабочую модель</small>{advisor_html(r['advisor'])}{health_html(r['health'])}{metrics_html(r['metrics'])}{adaptive_html(r['adaptive'])}<section><h2>Что делать сейчас</h2><h3>{e(ACTIONS[code])}</h3><p>{e(r['reason'])}</p><p><b>Следующее действие:</b> {e(next_steps[code])}</p><small>Код решения: {e(code)}</small></section><section><h2>Готовность к обучению</h2>{bar('Новые уникальные кандидаты',p['new'],p['min_new'])}{bar('Новые HARD-кандидаты',p['hard'],p['min_hard'])}<p>Оба порога нужны для рекомендации обучения. Это предварительные правила, не прогноз улучшения качества.</p><small>Исходная точка: {e(r.get('baseline') or 'не установлена')}</small></section><section><h2>Накопленные данные</h2><p>Заданий: <b>{d['jobs']}</b> · Уникальных кандидатов: <b>{len(d['samples'])}</b></p><table><tr><th>Категория</th><th>Количество</th><th>Что означает</th></tr>{rows}</table><h3>Причины отклонения</h3><ul>{details(d['reasons'])}</ul><h3>Маршруты обработки кандидатов</h3><ul>{details(d['routes'])}</ul></section><section><h2>Качество CNN</h2><p>Подтверждённые ошибки CNN: <b>неизвестно</b>. Ошибки OCR, HARD и отклонения коллектора не доказывают ошибку CNN. Для оценки нужны независимые размеченные фотографии.</p>{comp}</section><section><h2>Диагностика файлов</h2><ul>{errors}</ul><p>Отчёт не запускает обучение и не меняет веса.</p><code>python -m App.train.iq_controller</code></section></html>'''
